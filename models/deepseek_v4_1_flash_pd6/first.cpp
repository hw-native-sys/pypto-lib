// Copyright (c) PyPTO Contributors.
// SPDX-License-Identifier: CANN-Open-Software-License-2.0 AND MIT
// DeepGEMM-Ascend: 3a35326271b069b8b5bf1a754435acd6cc91575b
// DeepSelect: bfa4507d935f17ebfc3d0f00ff7d3c9a4d0e5c18
// Third-party portions are distributed under the following license:
/*
MIT License

Copyright (c) 2026 DeepSeek (DeepGEMM-Ascend)
Copyright (c) 2025 DeepSeek (DeepSelect)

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

#ifdef __cpp_concepts
#undef __cpp_concepts
#endif
#include <utils/debug/asc_assert.h>
#if defined(__DAV_VEC__)
#include <adv_api/sort/sort.h>
#endif
#include "tensor.h"
#include "intrinsic.h"

namespace {
enum Stage : int64_t {
    kMetadata = 0,
    kAttention = 1,
    kScore = 2,
    kPool = 3,
    kScoreCandidates = 4,
    kReindexSelect = 5,
    kIndexQRopeFp4 = 6,
    kReindexPlan = 7,
    kReindexBuild = 8,
    kReindexFirst = 9,
    kReindexReuse = 10,
};

template <typename T>
__aicore__ inline __gm__ T* data(__gm__ int64_t* args, int slot) {
    auto tensor = reinterpret_cast<__gm__ Tensor*>(args[slot]);
    return reinterpret_cast<__gm__ T*>(tensor->buffer.addr) + tensor->start_offset;
}
}

#include <c_api/asc_simd.h>
#if defined(__DAV_VEC__)
// Parse CANN hardware type aliases before PTO imports its A5 types into global lookup.
#include <adv_api/sort/sort.h>
#include <kernel_operator.h>
#endif
// DeepGEMM-Ascend: common.hpp
// CLion uses a regular C++ frontend, so load the CCE shim before any CANN header.
// The real device compiler does not define __CLION_IDE__ and is unaffected.
#ifdef __CLION_IDE__
#define __CCE_STUB_DISABLE_ADDRESS_SPACE_QUALIFIERS__
#define __CCE_STUB_USE_LOCAL_WRAPPER__
#define __CCE_AICORE_SUPPORT_SIMT__
#define __clang__
#include <cce_stubs/cce_stubs.h>
#endif

// Shared definitions used by BOTH host (csrc/) and device (deep_gemm/include) code.
// This header is pure C++: no <kernel_operator.h>, no intrinsics, so it can be included
// from host translation units. Keep it dependency-free.

#include <cstddef>
#include <cstdint>
#include <utility>

// The device compiler (bisheng) defines __CCE__ and provides __aicore__ / __gm__. On the
// host these are not keywords, so define them away — this lets a handful of small types
// (e.g. gm_ptr below) be shared verbatim between host and device translation units.
#ifndef __CCE__
#define __aicore__
#define __gm__
#endif

// Keep both mixed-kernel paths visible to the host indexer.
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
__aicore__ constexpr auto ceil_div(T1 a, T2 b) -> decltype(a + b) { return (a + b - 1) / b; }

template <typename T1, typename T2>
__aicore__ constexpr auto align(T1 a, T2 b) -> decltype(a + b) { return (a + b - 1) / b * b; }
#endif

template <typename T1, typename T2>
__aicore__ constexpr auto aligned(T1 a, T2 b) -> decltype(a + b) { return (a + b - 1) / b * b; }

// Ascend 950DT core topology
inline constexpr uint32_t kNumAICores = 32;
inline constexpr uint32_t kNumAIVs = 2 * kNumAICores;

inline constexpr uint32_t L1SizeBytes = 512 * 1024;   // L1 per core
inline constexpr uint32_t L0ASizeBytes = 64 * 1024;   // L0A
inline constexpr uint32_t L0BSizeBytes = 64 * 1024;   // L0B
inline constexpr uint32_t L0CSizeBytes = 256 * 1024;  // L0C (fp32 accumulator)
inline constexpr uint32_t UBSizeBytes = 256 * 1024;   // UB
inline constexpr uint32_t kDCacheLineBytes = 64;
inline constexpr uint32_t kL2SectorBytes = 128;
inline constexpr uint32_t kNumPipeEvents = 8;

inline constexpr uint32_t FRAC_MN = 16;      // NZ fractal M/N rows
inline constexpr uint32_t MX_ADDR_DIV = 16;  // MX dst address encoding divisor
inline constexpr uint32_t MX_SF_DIVISOR = 64;  // K-elements per SF pair

#ifdef __CCE__
// only bisheng has float4_e2m1x2_t defined; host code does not
template <typename T>
__aicore__ constexpr bool is_fp4() { return std::is_same_v<T, float4_e2m1x2_t>; }

template <typename T>
__aicore__ constexpr uint32_t get_frac_k() {
    if constexpr (is_fp4<T>()) {
        return 64;  // one MX SF pair
    } else {
        return 32 / sizeof(T);  // 32 bytes per C0 / K-elements per byte
    }
}
#endif

enum class Major : uint8_t { K, MN };

__aicore__ constexpr bool is_k_major(Major m) { return m == Major::K; }
__aicore__ constexpr bool is_mn_major(Major m) { return m == Major::MN; }

enum class GemmType : uint8_t {
    Normal,
    MGroupedContiguousWithPsumLayout,
    KGroupedContiguousWithPsumLayout,
    Batched,
};

// Runtime state shared by host classes and device operators.
namespace epilogue {
struct Args {
    float alpha = 1.0f;
    uintptr_t sfd = 0;
    uint64_t sfd_stride = 0;
    uint32_t shape_n = 0;
    uintptr_t bias = 0;
};
} // namespace epilogue

__aicore__ constexpr bool is_m_grouped(GemmType t) {
    return t == GemmType::MGroupedContiguousWithPsumLayout;
}
__aicore__ constexpr bool is_k_grouped(GemmType t) {
    return t == GemmType::KGroupedContiguousWithPsumLayout;
}
__aicore__ constexpr bool is_grouped(GemmType t) {
    return is_m_grouped(t) || is_k_grouped(t);
}
__aicore__ constexpr bool is_batched(GemmType t) {
    return t == GemmType::Batched;
}

#ifndef __CCE__
// Mirror C API enum names for host JIT formatting without Bisheng headers.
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
    uint64_t stride_batch;

    using ptr_t = __gm__ T*;
    using dtype_t = T;
    static constexpr Major major = kMajor;

    constexpr __aicore__ gm_ptr(uint64_t stride_outer, uintptr_t addr = 0, uint64_t stride_batch = 0) :
        addr(addr), stride_outer(stride_outer), stride_batch(stride_batch) {}

#ifdef __CCE__
    template <typename dst_dtype_t = dtype_t>
    __aicore__ __gm__ dst_dtype_t* ptr() const {
        return reinterpret_cast<__gm__ dst_dtype_t*>(addr);
    }

    constexpr __aicore__ gm_ptr index(uint64_t mn_idx, uint64_t k_idx) const {
        constexpr uint64_t pack_size = is_fp4<dtype_t>() ? 2 : 1;
        gm_ptr r = *this;
        if constexpr (kMajor == Major::K) {
            r.addr += sizeof(dtype_t) * (mn_idx * stride_outer + k_idx / pack_size);
        } else {
            r.addr += sizeof(dtype_t) * (k_idx * stride_outer + mn_idx / pack_size);
        }
        return r;
    }

    constexpr __aicore__ gm_ptr group(uint64_t group_idx, uint64_t shape_mn, uint64_t shape_k) const {
        constexpr uint64_t pack_size = is_fp4<dtype_t>() ? 2 : 1;
        gm_ptr r = *this;
        r.addr += group_idx * shape_mn * shape_k / pack_size * sizeof(dtype_t);
        return r;
    }
#endif

    constexpr __aicore__ gm_ptr operator+(uint64_t elems) const {
        gm_ptr r = *this;
        r.addr += elems * sizeof(dtype_t);
        return r;
    }

    constexpr __aicore__ gm_ptr batch(uint64_t idx) const {
        gm_ptr r = *this;
        r.addr += idx * stride_batch * sizeof(dtype_t);
        return r;
    }
};

} // namespace deep_gemm

// DeepGEMM-Ascend: ascend/tile_ptr.hpp
#include <c_api/asc_simd.h>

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
    const uint64_t shape_mn, shape_k;  // GEMM operand dimensions (logical, layout-invariant)
    static constexpr Major major = MAJOR;

    using dtype_t = elem_t;

    // K-elements per type-slot: fp4 (float4_e2m1x2_t) packs 2, all others 1.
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

    // Byte-granular addressing for NZ fractal layouts (element/stage strides do not apply).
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

// gm_ptr<T, Major> (the GM operand handle) lives in common.hpp so the host
// can build one and pass it as a kernel launch argument.

} // namespace deep_gemm

// DeepGEMM-Ascend: ascend/copy.hpp
#include <c_api/asc_simd.h>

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
                         /* burst_num */ shape_m,
                         /* burst_len */ shape_n * sizeof(dtype_t),
                         l2_ctrl,
                         /* burst_dst_stride */ dst_stride_bytes,
                         /* burst_src_stride */ shape_n * sizeof(dtype_t));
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

template <typename T, Major M>
__aicore__ inline void copy_gm_to_ub(
    ub_ptr<T> dst, gm_ptr<T, M> src,
    uint32_t valid_m, uint32_t valid_k,
    asc_load_l2_cache_mode l2_ctrl = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
    bool enable_constant_pad = false
) {
    const uint32_t rows = M == Major::K ? valid_m : valid_k;
    const uint32_t cols = M == Major::K ? valid_k : valid_m;
    constexpr uint32_t kBlockElems = 32 / sizeof(T);
    const uint8_t right_padding = static_cast<uint8_t>((kBlockElems - cols % kBlockElems) % kBlockElems);
    copy_gm_to_ub(dst, src.ptr(), rows, cols * sizeof(T), src.stride_outer * sizeof(T), dst.shape_n * sizeof(T),
                  l2_ctrl, right_padding, enable_constant_pad);
}

template <typename dtype_t>
__aicore__ inline void copy_gm_to_ub(
    __ubuf__ dtype_t* dst_ptr, __gm__ dtype_t* src_ptr,
    uint64_t shape_m, uint64_t shape_n,
    uint64_t src_stride_bytes,
    asc_load_l2_cache_mode l2_ctrl = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM
) {
    asc_copy_gm2ub_align(dst_ptr, src_ptr,
                         /* burst_num */ shape_m,
                         /* burst_len */ shape_n * sizeof(dtype_t),
                         /* left_padding */ 0,
                         /* right_padding */ 0,
                         /* data_select */ false,
                         /* l2_cache_ctl */ l2_ctrl,
                         /* burst_src_stride */ src_stride_bytes,
                         /* burst_dst_stride */ shape_n * sizeof(dtype_t));
}

template <typename T>
__aicore__ inline void copy_gm_to_ub(
    ub_ptr<T> dst, __gm__ T* src,
    uint64_t src_stride_bytes,
    asc_load_l2_cache_mode l2_ctrl = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM
) {
    asc_copy_gm2ub_align(dst.ptr(), src,
                         /* burst_num */ dst.shape_m,
                         /* burst_len */ dst.shape_n * sizeof(T),
                         /* left_padding */ 0,
                         /* right_padding */ 0,
                         /* data_select */ false,
                         /* l2_cache_ctl */ l2_ctrl,
                         /* burst_src_stride */ src_stride_bytes,
                         /* burst_dst_stride */ dst.shape_n * sizeof(T));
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
                                 /* stride */ src.stride_outer * sizeof(int16_t),
                                 /* l2ctrl */ l2_ctrl,
                                 /* n (rows) */ sf_pairs,
                                 /* d (cols) */ mn_elems,
                                 /* batch_stride */ src_batch_stride_bytes,
                                 /* small */ false);
        } else {
            asc_copy_gm2l1_nd2nz(dst.ptr(), src.ptr(),
                                 /* stride */ src.stride_outer * sizeof(int16_t),
                                 /* l2ctrl */ l2_ctrl,
                                 /* n (rows) */ sf_pairs,
                                 /* d (cols) */ mn_elems,
                                 /* batch_stride */ src_batch_stride_bytes,
                                 /* small */ false);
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
        } else if constexpr (std::is_same_v<T, int8_t> || std::is_same_v<T, uint8_t>) {
            return scalar ? asc_quant_mode::QF322B8_PRE : asc_quant_mode::VQF322B8_PRE;
        } else if constexpr (std::is_same_v<T, int4x2_t>) {
            return scalar ? asc_quant_mode::QF322S4_PRE : asc_quant_mode::VQF322S4_PRE;
        } else if constexpr (std::is_same_v<T, hifloat8_t>) {
            return scalar ? asc_quant_mode::QF322HIF8_PRE : asc_quant_mode::VQF322HIF8_PRE;
        } else {
            static_assert(!std::is_same_v<T, T>, "Unsupported quantization type");
        }
    } else if constexpr (std::is_same_v<ST, int32_t>) {
        if constexpr (std::is_same_v<T, int32_t>) {
            return asc_quant_mode::NoQuant;
        } else if constexpr (std::is_same_v<T, int8_t>) {
            return scalar ? asc_quant_mode::REQ8 : asc_quant_mode::VREQ8;
        } else if constexpr (std::is_same_v<T, int4x2_t>) {
            return scalar ? asc_quant_mode::REQ4 : asc_quant_mode::VREQ4;
        } else if constexpr (std::is_same_v<T, bfloat16_t>) {
            return scalar ? asc_quant_mode::DEQF16 : asc_quant_mode::VDEQF16;
        } else {
            static_assert(!std::is_same_v<T, T>, "Unsupported quantization type");
        }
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
    bool transpose_out = false,  // false: write row-major [M, N]; true: col-major [N, M]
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
    bool transpose_out = false,  // false: write row-major [M, N]; true: col-major [N, M]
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

template <typename T>
__aicore__ inline void fill_l1(
    __cbuf__ T* dst, T value,
    uint32_t num_rows, uint32_t col_blks_32b,
    uint32_t dst_gap_32b
) {
    asc_fill_value_config config;
    config.repeat = num_rows;
    config.blk_num = col_blks_32b;
    config.dst_gap = dst_gap_32b;
    using value_t = std::conditional_t<std::is_integral_v<T>, uint32_t, T>;
    asc_fill_l1(dst, static_cast<value_t>(value), config);
}

template <typename T, Major M>
__aicore__ inline void fill_tail_block(l1_ptr<T, M> ptr, uint32_t actual_k) {
    static_assert(sizeof(T) == 1, "Expect 8-bit (fp8) or packed-4bit (fp4) data type");
    constexpr uint32_t FRAC_K = get_frac_k<T>();
    const uint32_t k64 = aligned(actual_k, 64);
    if constexpr (M == Major::K) {
        const uint32_t nz32 = aligned(actual_k, 32);
        if (nz32 < k64) {
            fill_l1(reinterpret_cast<__cbuf__ int16_t*>(ptr.ptr() + (nz32 / 32) * ptr.shape_mn * 32),
                    static_cast<int16_t>(0),
                    /* num_rows */ 1,
                    /* col_blks_32b */ ptr.shape_mn,
                    /* dst_gap_32b */ 0);
        }
    } else {
        if (actual_k < k64) {
            fill_l1(reinterpret_cast<__cbuf__ int16_t*>(ptr.ptr() + actual_k * 32),
                    static_cast<int16_t>(0),
                    /* num_rows */ ptr.shape_mn / FRAC_K,
                    /* col_blks_32b */ k64 - actual_k,
                    /* dst_gap_32b */ ptr.shape_k - (k64 - actual_k));
        }
    }
}

template <typename T>
__aicore__ inline void fill_mn_tail_block(l1_ptr<T, Major::K> ptr, uint32_t actual_mn, uint32_t padded_mn) {
    static_assert(sizeof(T) == 1, "Expect 8-bit (fp8) or packed-4bit (fp4) data type");
    // ptr.shape_mn remains the physical NZ stride; padded_mn only bounds the
    // region consumed by the following L1->L0 transfer.
    if (actual_mn >= padded_mn) return;
    const uint32_t k_blocks = ptr.shape_k / get_frac_k<T>();  // one 32B row per C0
    fill_l1(reinterpret_cast<__cbuf__ int16_t*>(ptr.ptr() + actual_mn * 32), static_cast<int16_t>(0),
            /* num_rows */ k_blocks, /* col_blks_32b */ padded_mn - actual_mn,
            /* dst_gap_32b */ ptr.shape_mn - (padded_mn - actual_mn));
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

// DeepGEMM-Ascend: ascend/sync.hpp
#include <c_api/asc_simd.h>

namespace deep_gemm {

// New typed PIPE interface; existing kernels will migrate incrementally
// One directed PIPE event; base + stage_idx selects a staged event
// The parameter type checks the PIPE directions written at each call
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

// New intra-block interface; existing callers will migrate incrementally
// kSubblock selects the AIC/AIV0 or AIC/AIV1 connection; kPipe is local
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

template <pipe_t pipe, pipe_t tpipe, uint32_t size, uint32_t offset = 0>
__aicore__ inline void set_flags() {
    for (uint32_t i = 0; i < size; i++)
        asc_sync_notify(pipe, tpipe, static_cast<event_t>(offset + i));
}

template <pipe_t pipe, pipe_t tpipe, uint32_t size, uint32_t offset = 0>
__aicore__ inline void wait_flags() {
    for (uint32_t i = 0; i < size; i++)
        asc_sync_wait(pipe, tpipe, static_cast<event_t>(offset + i));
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

} // namespace deep_gemm

#include <pto/pto-inst.hpp>
// DeepGEMM-Ascend: scheduler/mqa_logits.hpp
namespace deep_gemm {

template <uint32_t kNumQTokensPerBlock, uint32_t kSplitKV, uint32_t kNumCores>
struct MQALogitsScheduler {
    uint32_t current_q_block_idx;
    uint32_t num_q_blocks;
    uint32_t num_q_tokens;
    uint32_t num_kv_tokens;
    uint32_t block_kv_end;
    __gm__ uint32_t* cu_seq_len_k_start;
    __gm__ uint32_t* cu_seq_len_k_end;
    uint32_t num_heads;

    __aicore__ MQALogitsScheduler(
        uint32_t core_id, uint32_t num_q_tokens, uint32_t num_kv_tokens,
        __gm__ uint32_t* cu_seq_len_k_start, __gm__ uint32_t* cu_seq_len_k_end,
        uint32_t num_heads
    ):
        current_q_block_idx(core_id),
        num_q_blocks(ceil_div(num_q_tokens, kNumQTokensPerBlock)),
        num_q_tokens(num_q_tokens),
        num_kv_tokens(num_kv_tokens),
        cu_seq_len_k_start(cu_seq_len_k_start),
        cu_seq_len_k_end(cu_seq_len_k_end),
        num_heads(num_heads) {}

    __aicore__ bool next_q_block(uint32_t& q_block_idx, uint32_t& kv_token_base, uint32_t& num_kv_splits) {
        if (current_q_block_idx >= num_q_blocks)
            return false;

        q_block_idx = current_q_block_idx;
        current_q_block_idx += kNumCores;

        uint32_t start = 0xffffffffu;
        uint32_t end = 0;
        const uint32_t q_base = q_block_idx * kNumQTokensPerBlock;
        for (uint32_t q_idx = 0; q_idx < kNumQTokensPerBlock; ++q_idx) {
            const uint32_t row_idx = min(q_base + q_idx, num_q_tokens - 1);
            const uint32_t row_start = min(cu_seq_len_k_start[row_idx], num_kv_tokens);
            const uint32_t row_end = min(cu_seq_len_k_end[row_idx], num_kv_tokens);
            start = min(start, row_start);
            end = max(end, row_end);
        }
        block_kv_end = end;
        kv_token_base = start / 8 * 8;
        num_kv_splits = ceil_div(end - kv_token_base, kSplitKV);
        return true;
    }

    __aicore__ uint32_t get_q_base(uint32_t q_block_idx) const {
        return q_block_idx * kNumQTokensPerBlock;
    }
    __aicore__ uint32_t get_num_q_tokens_in_block(uint32_t q_block_idx) const {
        return min(kNumQTokensPerBlock, num_q_tokens - get_q_base(q_block_idx));
    }
    // NOTES: SF strides are in int16_t elements, not bytes.
    __aicore__ uint32_t get_q_sf_stride() const {
        return num_q_tokens * num_heads;
    }
    __aicore__ uint32_t get_kv_token_offset(uint32_t kv_token_base, uint32_t split_idx) const {
        return kv_token_base + split_idx * kSplitKV;
    }
    __aicore__ uint32_t get_num_kv_block_tokens(uint32_t kv_token_base, uint32_t split_idx) const {
        const uint32_t offset = get_kv_token_offset(kv_token_base, split_idx);
        return offset < block_kv_end ? min(kSplitKV, block_kv_end - offset) : 0;
    }
    __aicore__ uint32_t get_kv_sf_stride() const {
        return num_kv_tokens;
    }
};

} // namespace deep_gemm

// DeepGEMM-Ascend: scheduler/paged_mqa_logits.hpp
namespace deep_gemm {

struct PagedMQARequestInfo {
    uint32_t q_token_start;
    uint32_t num_q_tokens;
    uint32_t context_len;
    uint32_t num_q_blocks;
};

__host_aicore__ constexpr uint32_t mqa_request_context_len(uint32_t q, uint32_t count, __gm__ uint32_t* context_lens) {
    uint32_t context_len = 0;
    for (uint32_t row = q; row < q + count; ++row)
        context_len = context_len > context_lens[row] ? context_len : context_lens[row];
    return context_len;
}

template <uint32_t kNumQTokensPerBlock>
__aicore__ inline PagedMQARequestInfo make_paged_mqa_request(uint32_t q, uint32_t num_q_tokens,
                                                             __gm__ uint32_t* context_lens,
                                                             __gm__ uint32_t* indices) {
    uint32_t count = 1;
    while (q + count < num_q_tokens && indices[q + count] == indices[q])
        ++count;
    return {
        .q_token_start=q,
        .num_q_tokens=count,
        .context_len=mqa_request_context_len(q, count, context_lens),
        .num_q_blocks=ceil_div(count, kNumQTokensPerBlock),
    };
}

template <uint32_t kNumQTokensPerBlock, uint32_t kSplitKV, uint32_t kPageSizeValue, uint32_t kNumHeads>
struct PagedMQALogitsScheduler {
    static constexpr uint32_t kPageSize = kPageSizeValue;

    uint32_t num_q_tokens;
    __gm__ uint32_t* context_lens;
    __gm__ uint32_t* indices;
    __gm__ uint32_t* block_table;
    uint32_t block_table_row_stride;
    uint64_t kv_page_stride_bytes;
    uint64_t sf_page_stride_bytes;
    uint32_t q_token_idx;
    uint32_t kv_split_idx;
    uint32_t end_q_token_idx;
    uint32_t end_kv_split_idx;
    PagedMQARequestInfo request;
    uint32_t current_q_block_idx = 0;

    __aicore__ PagedMQALogitsScheduler(
        uint32_t core_id, uint32_t num_q_tokens,
        __gm__ uint32_t* context_lens, __gm__ uint32_t* indices,
        __gm__ uint32_t* metadata, __gm__ uint32_t* block_table,
        uint32_t block_table_row_stride, uint64_t kv_page_stride_bytes, uint64_t sf_page_stride_bytes
    ):
        num_q_tokens(num_q_tokens),
        context_lens(context_lens),
        indices(indices),
        block_table(block_table),
        block_table_row_stride(block_table_row_stride),
        kv_page_stride_bytes(kv_page_stride_bytes),
        sf_page_stride_bytes(sf_page_stride_bytes) {
        const uint32_t metadata_idx = core_id * 2;
        q_token_idx = metadata[metadata_idx];
        kv_split_idx = metadata[metadata_idx + 1];
        end_q_token_idx = metadata[metadata_idx + 2];
        end_kv_split_idx = metadata[metadata_idx + 3];
        if (!done())
            request = make_paged_mqa_request<kNumQTokensPerBlock>(q_token_idx, num_q_tokens, context_lens, indices);
    }

    __aicore__ bool done() const {
        return q_token_idx >= num_q_tokens ||
               (q_token_idx == end_q_token_idx && kv_split_idx >= end_kv_split_idx);
    }
    __aicore__ bool next_q_block(uint32_t& q_block_idx, uint32_t& kv_token_base, uint32_t& num_kv_splits) {
        while (!done()) {
            const uint32_t split_end = request.q_token_start == end_q_token_idx ? end_kv_split_idx : ceil_div(request.context_len, kSplitKV);
            if (current_q_block_idx == request.num_q_blocks) {
                current_q_block_idx = 0;
                kv_split_idx = split_end;
            }
            if (kv_split_idx < split_end) {
                q_block_idx = current_q_block_idx++;
                // Scheduler state stays in split units; the shared kernel consumes token units.
                kv_token_base = kv_split_idx * kSplitKV;
                num_kv_splits = split_end - kv_split_idx;
                return true;
            }
            if (request.q_token_start == end_q_token_idx)
                break;
            q_token_idx = request.q_token_start + request.num_q_tokens;
            kv_split_idx = 0;
            if (!done())
                request = make_paged_mqa_request<kNumQTokensPerBlock>(q_token_idx, num_q_tokens, context_lens, indices);
        }
        return false;
    }

    __aicore__ uint32_t get_q_base(uint32_t q_block_idx) const {
        return request.q_token_start + q_block_idx * kNumQTokensPerBlock;
    }
    __aicore__ uint32_t get_num_q_tokens_in_block(uint32_t q_block_idx) const {
        return min(kNumQTokensPerBlock, request.num_q_tokens - q_block_idx * kNumQTokensPerBlock);
    }
    __aicore__ bool has_multiple_q_blocks() const {
        return request.num_q_tokens > kNumQTokensPerBlock;
    }
    __aicore__ uint32_t get_kv_token_offset(uint32_t kv_token_base, uint32_t split_idx) const {
        return kv_token_base + split_idx * kSplitKV;
    }
    __aicore__ uint32_t get_num_kv_block_tokens(uint32_t kv_token_base, uint32_t split_idx) const {
        const uint32_t offset = get_kv_token_offset(kv_token_base, split_idx);
        return offset < request.context_len ? min(kSplitKV, request.context_len - offset) : 0;
    }
    __aicore__ uint32_t get_physical_page(uint32_t kv_token_base, uint32_t split_idx, uint32_t compact_page) const {
        const uint32_t logical_page_idx = get_kv_token_offset(kv_token_base, split_idx) / kPageSize + compact_page;
        return block_table[static_cast<uint64_t>(indices[request.q_token_start]) * block_table_row_stride +
                           logical_page_idx];
    }
    // Adjacent logical pages start at the smaller physical page; AIV restores reversed pairs.
    __aicore__ uint32_t get_physical_page_batch(uint32_t kv_token_base, uint32_t split_idx, uint32_t compact_page,
                                                uint32_t num_pages, uint32_t& first_page,
                                                uint32_t& page_gap) const {
        const uint32_t num_batch = min(2u, num_pages - compact_page);
        const uint32_t page0 = get_physical_page(kv_token_base, split_idx, compact_page);
        const uint32_t page1 = num_batch == 2 ? get_physical_page(kv_token_base, split_idx, compact_page + 1) : page0;
        first_page = min(page0, page1);
        page_gap = page0 > page1 ? page0 - page1 : page1 - page0;
        return num_batch;
    }
    __aicore__ uint64_t get_sf_page_offset_bytes(uint32_t physical_page) const {
        return physical_page * sf_page_stride_bytes;
    }
    __aicore__ uint64_t get_kv_page_offset_bytes(uint32_t physical_page) const {
        return physical_page * kv_page_stride_bytes;
    }
};

} // namespace deep_gemm

// DeepGEMM-Ascend: mqa_logits.hpp
#include <pto/pto-inst.hpp>

namespace deep_gemm {
using namespace __cce_simd;

// Normalize raw BF16 model weights with the original FP32 multiply and BF16 rounding.
template <uint32_t kMaxElems>
__aicore__ inline void mqa_logits_normalize_weights(
    __ubuf__ bfloat16_t* weights, __ubuf__ float* scratch, uint32_t num_elems
) {
#if defined(__DAV_VEC__)
    pto::Tile<pto::TileType::Vec, bfloat16_t, 1, kMaxElems, pto::BLayout::RowMajor, 1, pto::DYNAMIC> raw(num_elems);
    pto::Tile<pto::TileType::Vec, float, 1, kMaxElems, pto::BLayout::RowMajor, 1, pto::DYNAMIC> scaled(num_elems);
    pto::TASSIGN(raw, reinterpret_cast<uintptr_t>(weights));
    pto::TASSIGN(scaled, reinterpret_cast<uintptr_t>(scratch));
    pto::TCVT(scaled, raw, pto::RoundMode::CAST_RINT);
    pto::TMULS(scaled, scaled, 0.015625f);
    pto::TCVT(raw, scaled, pto::RoundMode::CAST_RINT);
#endif
}

// Pack adjacent scale pairs into the 16-token fragments consumed by L0B_MX.
__simd_vf__ inline void vf_mqa_logits_pack_scales(__ubuf__ int16_t* scales, uint32_t num_elems) {
    vector_bool mask = asc_create_mask_b16(PAT_ALL);
    vector_int16_t lane, low, high, pair, bits;
    asc_arange(lane, static_cast<int16_t>(0));
    asc_duplicate_scalar(bits, static_cast<int16_t>(FRAC_MN - 1));
    asc_and(low, lane, bits, mask);
    asc_shiftleft_scalar(low, low, 1, mask);
    asc_duplicate_scalar(bits, static_cast<int16_t>(FRAC_MN));
    asc_and(pair, lane, bits, mask);
    asc_shiftright_scalar(pair, pair, __builtin_ctz(FRAC_MN), mask);
    asc_duplicate_scalar(bits, static_cast<int16_t>(-2 * FRAC_MN));
    asc_and(high, lane, bits, mask);
    asc_add(low, low, pair, mask);
    asc_add(low, low, high, mask);
    for (uint32_t offset = 0; offset < num_elems; offset += asc_get_vf_len() / sizeof(int16_t)) {
        vector_int16_t src, dst;
        asc_loadalign(src, scales + offset);
        asc_gather(dst, src, reinterpret_cast<vector_uint16_t&>(low));
        asc_storealign(scales + offset, dst, mask);
    }
}

// Ascend 950 MTE3 requires a 32B-aligned UB source; GM address and length are unrestricted.
constexpr uint32_t kLogitsAlignElems = 32 / sizeof(bfloat16_t);

// Stage an unaligned row head through aligned UB scratch before MTE3.
__simd_vf__ inline void vf_mqa_logits_stage_head(__ubuf__ bfloat16_t* dst, __ubuf__ bfloat16_t* src) {
    vector_load_unalign desc;
    asc_loadunalign_pre(desc, src);
    vector_bfloat16_t v;
    asc_loadunalign(v, desc, src);
    asc_storealign(dst, v, asc_create_mask_b16(PAT_ALL));
}

template <uint32_t kScratchEventIdx>
__aicore__ inline void mqa_logits_store(
    __gm__ bfloat16_t* dst, __ubuf__ bfloat16_t* src,
    __ubuf__ bfloat16_t* scratch,
    uint32_t num_elems
) {
    const uint32_t src_misalignment = (reinterpret_cast<uintptr_t>(src) / sizeof(bfloat16_t)) & (kLogitsAlignElems - 1);
    const uint32_t num_prefix_elems = min(num_elems, (kLogitsAlignElems - src_misalignment) & (kLogitsAlignElems - 1));
    if (num_prefix_elems) {
        asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(kScratchEventIdx));
        vf_mqa_logits_stage_head(scratch, src);
        asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(kScratchEventIdx));
        asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(kScratchEventIdx));
        const uint32_t num_prefix_bytes = num_prefix_elems * sizeof(bfloat16_t);
        asc_copy_ub2gm_align(dst, scratch, 1, num_prefix_bytes, asc_store_l2_cache_mode::NOTALLOC_CLEAN,
                             num_prefix_bytes, num_prefix_bytes);
        asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(kScratchEventIdx));
    }
    if (num_prefix_elems < num_elems) {
        const uint32_t num_tail_bytes = (num_elems - num_prefix_elems) * sizeof(bfloat16_t);
        asc_copy_ub2gm_align(dst + num_prefix_elems, src + num_prefix_elems, 1, num_tail_bytes,
                             asc_store_l2_cache_mode::NOTALLOC_CLEAN, num_tail_bytes, num_tail_bytes);
    }
}

// Restore logical page order after gathering each pair in physical-address order.
// kPageSize=0 is continuous, 64 swaps two halves in one vector, and 128 swaps
// the destinations of two adjacent vectors.
template <uint32_t kPageSize>
__simd_callee__ inline void vf_mqa_logits_store_bf16(
    __ubuf__ bfloat16_t* dst, vector_bfloat16_t src,
    uint32_t reversed_pairs, uint32_t vec_idx
) {
    constexpr uint32_t kNumElemsPerVecReg = asc_get_vf_len() / sizeof(bfloat16_t);
    if constexpr (kPageSize == 128) {
        const uint32_t reversed = (reversed_pairs >> (vec_idx >> 1)) & 1u;
        dst += (vec_idx ^ reversed) * kNumElemsPerVecReg;
    } else {
        dst += vec_idx * kNumElemsPerVecReg;
    }
    if constexpr (kPageSize == 64) {
        const bool reversed = (reversed_pairs >> vec_idx) & 1u;
        if (reversed) {
            constexpr uint32_t kPageElems = kNumElemsPerVecReg / 2;
            vector_bool low_half = asc_create_mask_b16(PAT_VL64);
            vector_bool high_half;
            asc_not(high_half, low_half, asc_create_mask_b16(PAT_ALL));
            asc_storealign(dst + kPageElems, src, low_half);
            asc_storealign(dst - kPageElems, src, high_half);
            return;
        }
    }
    static_assert(kPageSize == 0 || kPageSize == 64 || kPageSize == 128);
    asc_storealign(dst, src, asc_create_mask_b16(PAT_ALL));
}

template <uint32_t kPageSize, uint32_t kNumElems, uint32_t kNumHeads, uint32_t kSplitKV, uint32_t kNumQueries>
__simd_vf__ inline void vf_mqa_logits_reduce(
    __ubuf__ bfloat16_t* score, __ubuf__ bfloat16_t* weights,
    __ubuf__ bfloat16_t* line,
    uint32_t q_local, uint32_t q_idx,
    uint32_t reversed_pairs
) {
    constexpr uint32_t kNumElemsPerVecReg = asc_get_vf_len() / sizeof(bfloat16_t);
    constexpr uint32_t kNumVecRegs = kNumElems / kNumElemsPerVecReg;
    static_assert(kNumElems % kNumElemsPerVecReg == 0 && kNumVecRegs >= 1 && kNumVecRegs <= 4);
    static_assert((kNumQueries == 1 || kNumQueries == 2) && kSplitKV == 512);
#if defined(PREFILL_FP32_HEAD_SUM)
    if constexpr (kPageSize == 128) {
        // Match the prefill expression: each product rounds to BF16, while
        // the head reduction accumulates in FP32 and rounds once at the end.
        constexpr uint32_t lanes = asc_get_vf_len() / sizeof(float);
        constexpr uint32_t pieces = kNumElems / lanes;
        const auto full = pset_b32(PAT_ALL);
        const auto full16 = pset_b16(PAT_ALL);
        vector_float sums[kNumQueries][pieces];
        #pragma unroll
        for (uint32_t q = 0; q < kNumQueries; ++q) {
            #pragma unroll
            for (uint32_t p = 0; p < pieces; ++p) {
                vdup(sums[q][p], 0.0f, full, MODE_ZEROING);
            }
        }
        #pragma unroll 1
        for (uint16_t h = 0; h < kNumHeads; ++h) {
            #pragma unroll
            for (uint32_t q = 0; q < kNumQueries; ++q) {
                vector_bfloat16_t weight;
                vlds(weight, weights, (q_idx + q) * kNumHeads + h, BRC_B16);
                const uint32_t base = ((q_local + q) * kNumHeads + h) * kNumElems;
                #pragma unroll
                for (uint32_t p = 0; p < pieces; ++p) {
                    vector_bfloat16_t value, product;
                    vector_float wide;
                    vlds(value, score, base + p * lanes, UNPK_B16);
                    vmul(product, value, weight, full16, MODE_ZEROING);
                    vcvt(wide, product, full, PART_EVEN);
                    vadd(sums[q][p], sums[q][p], wide, full, MODE_ZEROING);
                }
            }
        }
        #pragma unroll
        for (uint32_t q = 0; q < kNumQueries; ++q) {
            #pragma unroll
            for (uint32_t p = 0; p < pieces; ++p) {
                const uint32_t page = p / 2;
                const uint32_t reverse = (reversed_pairs >> (page / 2)) & 1u;
                const uint32_t offset = (page ^ reverse) * kNumElemsPerVecReg + (p % 2) * lanes;
                vector_bfloat16_t rounded;
                vcvt(rounded, sums[q][p], full, ROUND_R, RS_DISABLE, PART_EVEN);
                vsts(rounded, line, q * kSplitKV + offset, PK_B32, full);
            }
        }
        return;
    }
#endif
    vector_bool mask = asc_create_mask_b16(PAT_ALL);
    vector_bfloat16_t sum[kNumVecRegs][kNumQueries];
    #pragma unroll
    for (uint32_t vec_idx = 0; vec_idx < kNumVecRegs; ++vec_idx) {
        #pragma unroll
        for (uint32_t query_idx = 0; query_idx < kNumQueries; ++query_idx)
            asc_duplicate_scalar(sum[vec_idx][query_idx], static_cast<bfloat16_t>(0), mask);
    }

    __ubuf__ bfloat16_t* weight_ptr[kNumQueries];
    __ubuf__ bfloat16_t* score_ptr[kNumQueries];
    #pragma unroll
    for (uint32_t query_idx = 0; query_idx < kNumQueries; ++query_idx) {
        weight_ptr[query_idx] = weights + (q_idx + query_idx) * kNumHeads;
        score_ptr[query_idx] = score + (q_local + query_idx) * kNumHeads * kNumElems;
    }
    #pragma unroll 1
    for (uint32_t h = 0; h < kNumHeads; ++h) {
        vector_bfloat16_t weight[kNumQueries];
        #pragma unroll
        for (uint32_t query_idx = 0; query_idx < kNumQueries; ++query_idx)
            asc_loadalign_brc_postupdate(weight[query_idx], weight_ptr[query_idx], 1);
        #pragma unroll
        for (uint32_t vec_idx = 0; vec_idx < kNumVecRegs; ++vec_idx) {
            #pragma unroll
            for (uint32_t query_idx = 0; query_idx < kNumQueries; ++query_idx) {
                vector_bfloat16_t value;
                asc_loadalign_postupdate(value, score_ptr[query_idx], kNumElemsPerVecReg);
                asc_mula(sum[vec_idx][query_idx], value, weight[query_idx], mask);
            }
        }
    }

    #pragma unroll
    for (uint32_t vec_idx = 0; vec_idx < kNumVecRegs; ++vec_idx) {
        #pragma unroll
        for (uint32_t query_idx = 0; query_idx < kNumQueries; ++query_idx)
            vf_mqa_logits_store_bf16<kPageSize>(line + query_idx * kSplitKV, sum[vec_idx][query_idx], reversed_pairs, vec_idx);
    }
}

template <uint32_t kPageSize, uint32_t kNumQTokensPerTile, uint32_t kNumHeads, uint32_t kSplitKV>
__aicore__ inline uint32_t mqa_logits_reduce_queries(
    __ubuf__ bfloat16_t* score, __ubuf__ bfloat16_t* weight,
    __ubuf__ bfloat16_t* line,
    uint32_t q_local, uint32_t q_idx,
    uint32_t num_q_tokens_in_block, uint32_t issued_n,
    uint32_t reversed_pairs
) {
    uint32_t num_reduced_queries = 1;
    const auto reduce = [&](auto num_elems) __aicore__ {
        constexpr uint32_t kNumElems = decltype(num_elems)::value;
        if constexpr (kNumQTokensPerTile >= 2) {
            if (q_local + 1 < kNumQTokensPerTile && q_idx + 1 < num_q_tokens_in_block) {
                vf_mqa_logits_reduce<kPageSize, kNumElems, kNumHeads, kSplitKV, 2>(score, weight, line, q_local, q_idx,
                                                                                   reversed_pairs);
                num_reduced_queries = 2;
                return;
            }
        }
        vf_mqa_logits_reduce<kPageSize, kNumElems, kNumHeads, kSplitKV, 1>(score, weight, line, q_local, q_idx, reversed_pairs);
    };
    constexpr uint32_t kNumElemsPerVecReg = asc_get_vf_len() / sizeof(bfloat16_t);
    switch (issued_n / kNumElemsPerVecReg) {
        case 1: reduce(std::integral_constant<uint32_t, kNumElemsPerVecReg>{}); break;
        case 2: reduce(std::integral_constant<uint32_t, 2 * kNumElemsPerVecReg>{}); break;
        case 3: reduce(std::integral_constant<uint32_t, 3 * kNumElemsPerVecReg>{}); break;
        case 4: reduce(std::integral_constant<uint32_t, 4 * kNumElemsPerVecReg>{}); break;
        default: trap();  // Device diagnostic strings require a separate .rodata section.
    }
    return num_reduced_queries;
}

// Reduce consecutive logical BF16 tokens into eight-token candidate blocks.
__simd_vf__ inline void vf_mqa_logits_block_max(
    __ubuf__ bfloat16_t* dst, __ubuf__ bfloat16_t* src, __ubuf__ float* scratch,
    uint32_t valid_tokens, uint32_t block_begin, uint32_t last_block
) {
    mem_bar(VST_VLD);
    const auto full = pset_b32(PAT_ALL);
    uint32_t reduced_count = 8;
    const auto reduced = plt_b32(reduced_count, POST_UPDATE);
    vector_uint32_t lane, columns, blocks;
    vector_float value, maximum, negative_inf, positive_inf, quiet_nan;
    vector_bfloat16_t rounded, packed;
    vector_bool valid, newest, not_nan, block_has_nan;
    vci(reinterpret_cast<vector_int32_t&>(lane), 0, INC_ORDER);
    vdup(negative_inf, -__builtin_inff(), full, MODE_ZEROING);
    vdup(positive_inf, __builtin_inff(), full, MODE_ZEROING);
    vdup(quiet_nan, __builtin_nanf(""), reduced, MODE_ZEROING);
    for (uint16_t chunk = 0; chunk < (valid_tokens + 63) / 64; ++chunk) {
        vlds(rounded, src, chunk * 64, UNPK_B16);
        vcvt(value, rounded, full, PART_EVEN);
        vadds(columns, lane, uint32_t(chunk * 64), full, MODE_ZEROING);
        vcmps_lt(valid, columns, valid_tokens, full);
        vsel(value, value, negative_inf, valid);
        // Reserve +inf for a visible NaN during the eight-token max.
        vcmp_eq(not_nan, value, value, full);
        vmins(value, value, 3.3895313892515355e38f, full, MODE_ZEROING);
        vsel(value, value, positive_inf, not_nan);
        vcgmax(maximum, value, full);
        vcmp_eq(block_has_nan, maximum, positive_inf, reduced);
        vadds(blocks, lane, block_begin + chunk * 8, reduced, MODE_ZEROING);
        vcmps_eq(newest, blocks, last_block, reduced);
        vsel(maximum, positive_inf, maximum, newest);
        vsel(maximum, quiet_nan, maximum, block_has_nan);
        vsts(maximum, scratch, chunk * 8, NORM_B32, reduced);
    }
    mem_bar(VST_VLD);
    vlds(maximum, scratch, 0, NORM);
    vcvt(packed, maximum, full, ROUND_R, RS_DISABLE, PART_EVEN);
    vsts(packed, dst, 0, PK_B32, full);
}

template <
    bool kIsFP4,
    uint32_t kNumHeads, uint32_t kHeadDim,
    uint32_t kSplitKV, uint32_t kMadM, uint32_t kNumCDStages,
    uint32_t kNumQStages, uint32_t kNumKVStages, uint32_t kNumAccumStages,
    uint32_t kNumLogitsStages,
    uint32_t kPageSize,
    bool kUseAscendKVLayout,
    bool kEmitBlockMax,
    typename MakeScheduler
>
__aicore__ inline void mqa_logits_core_impl(
    gm_ptr<uint8_t, Major::K> q,
    gm_ptr<uint8_t, Major::K> kv,
    __gm__ int16_t* sf_q,
    __gm__ int16_t* sf_kv,
    gm_ptr<bfloat16_t, Major::K> weights,
    gm_ptr<bfloat16_t, Major::K> logits,
    gm_ptr<bfloat16_t, Major::K> block_scores,
    const MakeScheduler& make_scheduler, uint32_t core_id, uint32_t subblock_id
) {
    using Scheduler = decltype(make_scheduler(core_id));
    constexpr bool kIsPaged = kPageSize != 0;
    static_assert(kNumKVStages % 2 == 0, "SF stages alternate between two AIVs");
    static_assert(kSplitKV == 512, "MQA logits kernel expects bf16 SPLIT_KV=512");
    static_assert(kNumHeads >= 4 && kNumHeads <= 64 && kNumHeads % 4 == 0,
                  "Number of heads must be a multiple of 4 in [4, 64]");
    static_assert(kHeadDim == 64 || kHeadDim == 128, "Unsupported head dimension");
    using qk_dtype_t = std::conditional_t<kIsFP4, float4_e2m1x2_t, float8_e4m3_t>;

    constexpr uint32_t kNumVecElems = asc_get_vf_len() / sizeof(bfloat16_t);
    constexpr uint32_t MAD_M = kMadM;
    constexpr uint32_t MAD_M_PADDED = aligned(MAD_M, FRAC_MN);
    constexpr uint32_t MAD_N = kSplitKV;
    constexpr uint32_t MAD_K = kHeadDim;
    // Fixed 8-tile specialization: L0A capacity cap (8 * MAD_M_PADDED * D * 1B <= 64KB); runtime trims usage
    constexpr uint32_t kNumQHTilesPerBlock = 8;
    constexpr uint32_t kNumQHRowsPerBlock = kNumQHTilesPerBlock * MAD_M;
    constexpr uint32_t kNumPaddedQHRowsPerBlock = kNumQHTilesPerBlock * MAD_M_PADDED;
    constexpr uint32_t kNumQTokensPerBlock = kNumQHRowsPerBlock / kNumHeads;
    constexpr uint32_t kNumQTokensPerTile = MAD_M / kNumHeads;
    constexpr uint32_t kSFPairs = kHeadDim / MX_SF_DIVISOR;
    static_assert(kNumQHRowsPerBlock % kNumHeads == 0, "QH block must contain full query/head groups");
    static_assert(kNumCDStages == 2 || kNumCDStages == 4, "MQA logits currently supports 2 or 4 CD stages");
    static_assert(MAD_M % kNumHeads == 0, "MAD_M must contain full query/head groups");
    static_assert(kNumQTokensPerTile > 0, "AIV score slice must contain at least one query");
    static_assert(kSplitKV != 512 || kNumCDStages == 2, "SPLIT_KV=512 expects 2 CD stages to fit L0C");

    constexpr l1_ptr<qk_dtype_t, Major::K> l1q(kNumPaddedQHRowsPerBlock, kHeadDim, 0);
    constexpr l1_ptr<qk_dtype_t, Major::K> l1kv(kSplitKV, kHeadDim, l1q.offset(kNumQStages));
    constexpr l1_ptr<int16_t> l1_sf_q(kNumPaddedQHRowsPerBlock, kSFPairs, l1kv.offset(kNumKVStages));
    constexpr l1_ptr<int16_t> l1_sf_kv(kSplitKV, kSFPairs, l1_sf_q.offset(kNumQStages));
    constexpr l1_ptr<int16_t> l1_sf_q_tiles(MAD_M_PADDED, kSFPairs, l1_sf_q.addr);
    constexpr l0a_ptr<qk_dtype_t> l0a(MAD_M_PADDED, MAD_K);
    constexpr l0b_ptr<qk_dtype_t> l0b(MAD_N, MAD_K);
    constexpr l0c_ptr<float> l0c(MAD_M_PADDED, MAD_N);

    constexpr uint32_t kNumWeightStages = 2;
    constexpr ub_ptr<bfloat16_t> ub_accum(MAD_M_PADDED, MAD_N, 0);
    constexpr ub_ptr<bfloat16_t> ub_weights(kNumQTokensPerBlock, kNumHeads, ub_accum.offset(kNumAccumStages));
    constexpr ub_ptr<bfloat16_t> ub_logits(kNumQTokensPerTile, MAD_N, ub_weights.offset(kNumWeightStages));

    constexpr ub_ptr<bfloat16_t> ub_logits_head(1, asc_get_vf_len() / sizeof(bfloat16_t),
                                                    ub_logits.offset(kNumLogitsStages));
    // One row per Q block; the 8-element pad keeps each buffer 32B-aligned
    // (paged H=64 blocks hold a single token, so the raw count may not).
    constexpr ub_ptr<uint32_t> ub_seq_start(1, aligned(kNumQTokensPerBlock, 8), ub_logits_head.offset(1));
    constexpr ub_ptr<uint32_t> ub_seq_end(1, aligned(kNumQTokensPerBlock, 8), ub_seq_start.offset(1));
    constexpr uint32_t kNumSFUBStages = kNumKVStages / 2;
    constexpr ub_ptr<int16_t> ub_sf_kv(kIsPaged ? kSplitKV : 0, kSFPairs, ub_seq_end.offset(1));
    constexpr ub_ptr<float> ub_weight_fp32(1, kNumQTokensPerBlock * kNumHeads, ub_sf_kv.offset(kNumSFUBStages));
    constexpr ub_ptr<bfloat16_t> ub_block_scores(kEmitBlockMax ? kNumQTokensPerTile : 0, kSplitKV / 8,
                                                ub_weight_fp32.offset(1));
    constexpr ub_ptr<float> ub_block_scratch(kEmitBlockMax ? 1 : 0, kSplitKV / 8,
                                            ub_block_scores.offset(kNumLogitsStages));

    static_assert(l1_sf_kv.offset(kNumKVStages) <= L1SizeBytes, "L1 overflow");
    static_assert(l0a.offset(kNumQHTilesPerBlock) <= L0ASizeBytes, "L0A overflow");
    static_assert(l0b.offset(1) <= L0BSizeBytes, "L0B overflow");
    static_assert(l0c.offset(kNumCDStages) <= L0CSizeBytes, "L0C overflow");
    static_assert(ub_logits.offset(kNumLogitsStages) <= UBSizeBytes, "UB overflow");
    static_assert(ub_logits_head.offset(1) <= UBSizeBytes, "UB overflow");
    static_assert(ub_seq_end.offset(1) <= UBSizeBytes, "UB overflow");
    static_assert(ub_sf_kv.offset(kNumSFUBStages) <= UBSizeBytes, "UB overflow");
    static_assert(ub_weight_fp32.offset(1) <= UBSizeBytes, "UB overflow");
    static_assert(ub_block_scores.offset(kNumLogitsStages) <= UBSizeBytes, "UB overflow");
    static_assert(ub_block_scratch.offset(1) <= UBSizeBytes, "UB overflow");
    static_assert(!kEmitBlockMax || kIsPaged, "Candidate blocks require paged logits");
    static_assert(!kIsPaged || kNumAccumStages + kNumKVStages <= 16, "Scale flag overflow");

    auto scheduler = make_scheduler(core_id);
    const gm_ptr<int16_t, Major::K> sf_q_t(kSFPairs, reinterpret_cast<uintptr_t>(sf_q));
    const gm_ptr<qk_dtype_t, Major::K> q_t(q.stride_outer, q.addr, q.stride_batch);
    const gm_ptr<qk_dtype_t, Major::K> kv_t(kv.stride_outer, kv.addr, kv.stride_batch);
    uint32_t q_block_idx, kv_token_base, num_kv_splits;
    if ASCEND_IS_AIC {
        asc_set_mmad_direction_n();

        constexpr uint32_t kQEventBase = 0;
        constexpr uint32_t kKVEventBase = kNumQStages;
        set_flags<PIPE_M, PIPE_MTE1, 2>();
        set_flags<PIPE_MTE1, PIPE_MTE2, kNumQStages, kQEventBase>();
        set_flags<PIPE_MTE1, PIPE_MTE2, kNumKVStages, kKVEventBase>();
        // Scale slots retain their AIV owner across query blocks.
        if constexpr (kIsPaged)
            for (uint32_t stage_idx = 0; stage_idx < kNumKVStages; ++stage_idx)
                set_intra_block(PIPE_MTE1, (stage_idx ^ 1u) & 1u, kNumAccumStages + stage_idx);

        uint32_t q_stage_idx = 0;
        uint32_t kv_stage_idx = 0;
        uint32_t cd_stage_idx = 0;
        while (scheduler.next_q_block(q_block_idx, kv_token_base, num_kv_splits)) {
            const uint32_t q_base = scheduler.get_q_base(q_block_idx);
            const uint32_t num_q_tokens_in_block = scheduler.get_num_q_tokens_in_block(q_block_idx);
            const uint32_t num_qh_rows_in_block = num_q_tokens_in_block * kNumHeads;
            const uint32_t num_qh_tiles_in_block = ceil_div(num_qh_rows_in_block, MAD_M);

            asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(kQEventBase + q_stage_idx));
            if constexpr (MAD_M == MAD_M_PADDED) {
                fill_mn_tail_block(l1q[q_stage_idx], num_qh_rows_in_block, aligned(num_qh_rows_in_block, FRAC_MN));
                copy_gm_to_l1(l1q[q_stage_idx], q_t.index(q_base * kNumHeads, 0), num_qh_rows_in_block, kHeadDim,
                              asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
                copy_gm_to_l1_mx(l1_sf_q[q_stage_idx], sf_q_t.index(q_base * kNumHeads, 0), num_qh_rows_in_block,
                                 kSFPairs, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
            } else {
                const l1_ptr<qk_dtype_t> l1q_m_tiles(MAD_M_PADDED, get_frac_k<qk_dtype_t>(), l1q[q_stage_idx].addr);
                for (uint32_t qh_tile_idx = 0; qh_tile_idx < num_qh_tiles_in_block; ++qh_tile_idx) {
                    const uint32_t qh_base = qh_tile_idx * MAD_M;
                    const uint32_t num_m_rows = min(MAD_M, num_qh_rows_in_block - qh_base);
                    const uint32_t sf_q_tile_idx = q_stage_idx * kNumQHTilesPerBlock + qh_tile_idx;
                    const auto q_tile = l1q_m_tiles[qh_tile_idx].as_mad_aligned(kNumPaddedQHRowsPerBlock, kHeadDim);
                    const auto sf_q_tile = l1_sf_q_tiles[sf_q_tile_idx];
                    fill_mn_tail_block(q_tile, num_m_rows, MAD_M_PADDED);
                    copy_gm_to_l1(q_tile, q_t.index(q_base * kNumHeads + qh_base, 0), num_m_rows, kHeadDim,
                                  asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
                    copy_gm_to_l1_mx(sf_q_tile, sf_q_t.index(q_base * kNumHeads + qh_base, 0), num_m_rows, kSFPairs,
                                     asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
                }
            }
            asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(kQEventBase + q_stage_idx));

            asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(kQEventBase + q_stage_idx));
            asc_sync_wait(PIPE_M, PIPE_MTE1, EVENT_ID1);
            for (uint32_t qh_tile_idx = 0; qh_tile_idx < num_qh_tiles_in_block; ++qh_tile_idx) {
                const uint32_t qh_base = qh_tile_idx * MAD_M;
                const uint32_t qh_padded_base = qh_tile_idx * MAD_M_PADDED;
                const uint32_t num_m_rows = min(MAD_M, num_qh_rows_in_block - qh_base);
                const auto l0a_tile = l0a[qh_tile_idx].as_mad_aligned(num_m_rows, MAD_K);
                copy_l1_to_l0a(l0a_tile, l1q[q_stage_idx], qh_padded_base, 0);
                copy_l1_to_l0a_mx(l0a_tile, l1_sf_q[q_stage_idx], qh_padded_base, 0, MAD_K);
            }
            asc_sync_notify(PIPE_MTE1, PIPE_M, EVENT_ID1);

            // GM-backed tile check; the AIV branch defines the UB-backed twin
            const auto is_tile_active = [&](uint32_t q_tile_base, uint32_t kv_idx, uint32_t kv_end) __aicore__ -> bool {
                for (uint32_t q_idx = q_tile_base; q_idx < min(q_tile_base + kNumQTokensPerTile, num_q_tokens_in_block); ++q_idx) {
                    const uint32_t row = q_base + q_idx;
                    if constexpr (kIsPaged) {
                        if (kv_idx < scheduler.context_lens[row])
                            return true;
                    } else if (kv_idx < scheduler.cu_seq_len_k_end[row] &&
                               scheduler.cu_seq_len_k_start[row] < kv_end) {
                        return true;
                    }
                }
                return false;
            };

            asc_sync_wait(PIPE_MTE1, PIPE_M, EVENT_ID1);
            for (uint32_t kv_split_idx = 0; kv_split_idx < num_kv_splits; ++kv_split_idx) {
                const uint32_t kv_idx = scheduler.get_kv_token_offset(kv_token_base, kv_split_idx);
                const uint32_t actual_kv = scheduler.get_num_kv_block_tokens(kv_token_base, kv_split_idx);
                const uint32_t issued_n = aligned(actual_kv, kNumVecElems);
                asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(kKVEventBase + kv_stage_idx));
                fill_mn_tail_block(l1kv[kv_stage_idx], actual_kv, issued_n);
                if constexpr (kIsPaged) {
                    const asc_load_l2_cache_mode kv_load_hint = scheduler.has_multiple_q_blocks()
                        ? asc_load_l2_cache_mode::NORMAL_LAST_VICTIM : asc_load_l2_cache_mode::NOTALLOC_KEEP;
                    const uint32_t num_pages = ceil_div(actual_kv, kPageSize);
                    for (uint32_t compact_page = 0; compact_page < num_pages; compact_page += 2) {
                        uint32_t first_page, page_gap;
                        const uint32_t num_batch = scheduler.get_physical_page_batch(kv_token_base, kv_split_idx, compact_page, num_pages, first_page, page_gap);
                        const auto page_src = kv_t + scheduler.get_kv_page_offset_bytes(first_page);
                        const auto page_dst = l1kv[kv_stage_idx].offset_bytes(compact_page * kPageSize * 32u);
                        const uint32_t valid_rows = min(kPageSize, actual_kv - compact_page * kPageSize);
                        copy_gm_to_l1<kUseAscendKVLayout>(page_dst, page_src, valid_rows, kHeadDim, kv_load_hint,
                                                          num_batch, kPageSize,
                                                          page_gap * scheduler.kv_page_stride_bytes);
                    }
                } else {
                    const gm_ptr<int16_t, Major::MN> sf_kv_t(scheduler.get_kv_sf_stride(), reinterpret_cast<uintptr_t>(sf_kv));
                    copy_gm_to_l1(l1kv[kv_stage_idx], kv_t.index(kv_idx, 0), actual_kv, kHeadDim,
                                  asc_load_l2_cache_mode::NOTALLOC_KEEP);
                    copy_gm_to_l1_mx(l1_sf_kv[kv_stage_idx], sf_kv_t.index(kv_idx, 0), actual_kv, kSFPairs,
                                     asc_load_l2_cache_mode::NOTALLOC_KEEP);
                }
                asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(kKVEventBase + kv_stage_idx));
                asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(kKVEventBase + kv_stage_idx));

                asc_sync_wait(PIPE_M, PIPE_MTE1, EVENT_ID0);
                const auto l0b_tile = l0b.as_mad_aligned(issued_n, MAD_K);
                copy_l1_to_l0b(l0b_tile, l1kv[kv_stage_idx], 0, 0);
                if constexpr (kIsPaged)
                    wait_intra_block(PIPE_MTE1, (kv_stage_idx ^ 1u) & 1u, kNumAccumStages + kv_stage_idx);
                copy_l1_to_l0b_mx(l0b_tile, l1_sf_kv[kv_stage_idx], 0, 0, MAD_K);
                if constexpr (kIsPaged)
                    set_intra_block(PIPE_MTE1, (kv_stage_idx ^ 1u) & 1u, kNumAccumStages + kv_stage_idx);
                asc_sync_notify(PIPE_MTE1, PIPE_M, EVENT_ID0);
                asc_sync_wait(PIPE_MTE1, PIPE_M, EVENT_ID0);

                // Alternate an unpaired tile between AIVs across KV splits.
                const uint32_t owner_offset = num_qh_tiles_in_block & kv_split_idx & 1;
                for (uint32_t qh_tile_idx = 0; qh_tile_idx < num_qh_tiles_in_block; ++qh_tile_idx) {
                    const uint32_t qh_base = qh_tile_idx * MAD_M;
                    const uint32_t q_tile_base = qh_base / kNumHeads;
                    // Skip tiles with no row window overlapping this split
                    if (!is_tile_active(q_tile_base, kv_idx, kv_idx + actual_kv))
                        continue;
                    const uint32_t num_m_rows = min(MAD_M, num_qh_rows_in_block - qh_base);
                    const auto l0c_tile = l0c[cd_stage_idx].as_mad_aligned(num_m_rows, issued_n);
                    const uint32_t accum_owner = (qh_tile_idx + owner_offset) & 1u;
                    const uint32_t accum_stage_idx = ((kv_split_idx * num_qh_tiles_in_block + qh_tile_idx) / 2) % kNumAccumStages;
                    mad(l0c_tile, l0a[qh_tile_idx], l0b_tile, num_m_rows, issued_n, MAD_K,
                        asc_unit_flag_mode::ENABLE_UPDATE, true);
                    wait_intra_block(PIPE_FIX, static_cast<uint8_t>(accum_owner),
                                     static_cast<uint8_t>(accum_stage_idx));
                    const auto accum_tile = ub_accum[accum_stage_idx].as_mad_aligned(num_m_rows, issued_n);
                    copy_l0c_to_ub(accum_tile, l0c_tile, num_m_rows, issued_n, asc_dual_dst_mode::DUAL_DST_DISABLE,
                                   accum_owner, infer_quant_mode<bfloat16_t, float>(), true, false,
                                   asc_unit_flag_mode::ENABLE_UPDATE);
                    set_intra_block(PIPE_FIX, accum_owner, accum_stage_idx);
                    cd_stage_idx = (cd_stage_idx + 1) % kNumCDStages;
                }
                asc_sync_notify(PIPE_M, PIPE_MTE1, EVENT_ID0);
                asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(kKVEventBase + kv_stage_idx));
                kv_stage_idx = (kv_stage_idx + 1) % kNumKVStages;
            }
            asc_sync_notify(PIPE_M, PIPE_MTE1, EVENT_ID1);
            asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(kQEventBase + q_stage_idx));
            q_stage_idx = (q_stage_idx + 1) % kNumQStages;
        }
    } else {
        const uint32_t sub_id = subblock_id;
        constexpr uint32_t kSFLoadEventIdx = kNumWeightStages;
        constexpr uint32_t kSFStoreEventIdx = kNumLogitsStages + 1;
        static_assert(!kIsPaged || kSFStoreEventIdx + kNumSFUBStages <= 8, "Scale event overflow");
        // Release accum stage on PIPE_V so it is not serialized behind the GM store.
        set_intra_blocks<PIPE_V, kNumAccumStages>(static_cast<uint8_t>(sub_id));
        set_flags<PIPE_MTE3, PIPE_V, kNumLogitsStages>();
        // Keep the shared head scratch single-buffered across MTE3 stores.
        static_assert(kNumLogitsStages < 8, "Scratch event id must fit the 8-id flag space");
        asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(kNumLogitsStages));
        set_flags<PIPE_V, PIPE_MTE2, kNumWeightStages>();
        if constexpr (kIsPaged)
            set_flags<PIPE_MTE3, PIPE_MTE2, kNumSFUBStages, kSFLoadEventIdx>();

        uint32_t logits_stage_idx = 0;
        uint32_t weight_stage_idx = 0;
        uint32_t kv_stage_idx = 0;
        // Keep the SF producer ahead across requests; the consumer retains its own cursor.
        auto sf_scheduler = scheduler;
        uint32_t sf_q_block_idx = 0, sf_kv_token_base = 0, num_sf_splits = 0, sf_split_idx = 0;
        uint32_t sf_num_pages[kNumSFUBStages] = {};
        const auto prefetch_sf_kv = [&](uint32_t kv_stage_idx) __aicore__ {
            if constexpr (kIsPaged) {
                const uint32_t sf_stage_idx = kv_stage_idx / 2;
                if (sf_split_idx == num_sf_splits) {
                    if (!sf_scheduler.next_q_block(sf_q_block_idx, sf_kv_token_base, num_sf_splits)) {
                        // An empty future slot issues no copy or ready notification.
                        if (sub_id == ((kv_stage_idx ^ 1u) & 1u)) sf_num_pages[sf_stage_idx] = 0;
                        return;
                    }
                    sf_split_idx = 0;
                }
                // Both AIVs advance; only the owner transfers this stage.
                const uint32_t kv_split_idx = sf_split_idx++;
                if (sub_id != ((kv_stage_idx ^ 1u) & 1u)) return;
                const uint32_t num_pages = ceil_div(
                    sf_scheduler.get_num_kv_block_tokens(sf_kv_token_base, kv_split_idx), kPageSize);
                sf_num_pages[sf_stage_idx] = num_pages;
                const asc_load_l2_cache_mode sf_load_hint = sf_scheduler.has_multiple_q_blocks()
                    ? asc_load_l2_cache_mode::NORMAL_LAST_VICTIM : asc_load_l2_cache_mode::NOTALLOC_KEEP;
                asc_sync_wait(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(kSFLoadEventIdx + sf_stage_idx));
                for (uint32_t compact_page = 0; compact_page < num_pages; compact_page += 2) {
                    uint32_t first_page, page_gap;
                    const uint32_t num_batch = sf_scheduler.get_physical_page_batch(
                        sf_kv_token_base, kv_split_idx, compact_page, num_pages, first_page, page_gap);
                    const auto sf_page_src = reinterpret_cast<__gm__ int16_t*>(
                        reinterpret_cast<uintptr_t>(sf_kv) + sf_scheduler.get_sf_page_offset_bytes(first_page));
                    copy_gm_to_ub(ub_sf_kv[sf_stage_idx].ptr() + compact_page * kPageSize * kSFPairs,
                        sf_page_src, num_batch, kPageSize * kSFPairs,
                        page_gap * sf_scheduler.sf_page_stride_bytes, sf_load_hint);
                }
                asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(kSFLoadEventIdx + sf_stage_idx));
            }
        };
        const auto publish_sf_kv = [&](uint32_t kv_stage_idx) __aicore__ {
            if constexpr (kIsPaged) {
                if (sub_id != ((kv_stage_idx ^ 1u) & 1u)) return;
                const uint32_t sf_stage_idx = kv_stage_idx / 2;
                const uint32_t num_pages = sf_num_pages[sf_stage_idx];
                if (!num_pages) return;
                asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(kSFLoadEventIdx + sf_stage_idx));
                if constexpr (!kUseAscendKVLayout && kSFPairs == 2)
                    vf_mqa_logits_pack_scales(ub_sf_kv[sf_stage_idx].ptr(), num_pages * kPageSize * kSFPairs);
                asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(kSFStoreEventIdx + sf_stage_idx));
                asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(kSFStoreEventIdx + sf_stage_idx));
                wait_intra_block(PIPE_MTE3, sub_id, kNumAccumStages + kv_stage_idx);
                asc_copy_ub2l1(l1_sf_kv[kv_stage_idx].ptr(), ub_sf_kv[sf_stage_idx].ptr(),
                    num_pages * kPageSize * kSFPairs * sizeof(int16_t));
                set_intra_block(PIPE_MTE3, sub_id, kNumAccumStages + kv_stage_idx);
                asc_sync_notify(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(kSFLoadEventIdx + sf_stage_idx));
            }
        };
        if constexpr (kIsPaged) {
            for (uint32_t stage_idx = 0; stage_idx < kNumKVStages; ++stage_idx)
                prefetch_sf_kv(stage_idx);
            for (uint32_t stage_idx = 0; stage_idx < kNumKVStages; ++stage_idx)
                publish_sf_kv(stage_idx);
        }

        while (scheduler.next_q_block(q_block_idx, kv_token_base, num_kv_splits)) {
            const uint32_t q_base = scheduler.get_q_base(q_block_idx);
            const uint32_t num_q_tokens_in_block = scheduler.get_num_q_tokens_in_block(q_block_idx);
            const uint32_t num_qh_rows_in_block = num_q_tokens_in_block * kNumHeads;
            const uint32_t num_qh_tiles_in_block = ceil_div(num_qh_rows_in_block, MAD_M);
            // Per-Q-block seq bounds via MTE2, reused across all KV splits
            if constexpr (kIsPaged) {
                copy_gm_to_ub(ub_seq_end.ptr(), scheduler.context_lens + q_base, 1, num_q_tokens_in_block,
                              num_q_tokens_in_block * sizeof(uint32_t), asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
            } else {
                copy_gm_to_ub(ub_seq_start.ptr(), scheduler.cu_seq_len_k_start + q_base, 1, num_q_tokens_in_block,
                              num_q_tokens_in_block * sizeof(uint32_t), asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
                copy_gm_to_ub(ub_seq_end.ptr(), scheduler.cu_seq_len_k_end + q_base, 1, num_q_tokens_in_block,
                              num_q_tokens_in_block * sizeof(uint32_t), asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
            }
            // Scalar UB reads run on PIPE_S, outside the V/MTE2/MTE3 event triads; order them
            // after the seq copies with a (MTE2, PIPE_S) flag pair (set/wait share arg order).
            asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID0);
            // UB-backed seq bounds; serve the tile check and store paths
            const auto seq_ks = [&](uint32_t q_in_block) __aicore__ -> uint32_t {
                return kIsPaged ? 0u : ub_seq_start.ptr()[q_in_block];
            };
            const auto seq_ke = [&](uint32_t q_in_block) __aicore__ -> uint32_t {
                return ub_seq_end.ptr()[q_in_block];
            };
            const auto is_tile_active = [&](uint32_t q_tile_base, uint32_t kv_idx, uint32_t kv_end) __aicore__ -> bool {
                for (uint32_t q_idx = q_tile_base; q_idx < min(q_tile_base + kNumQTokensPerTile, num_q_tokens_in_block); ++q_idx) {
                    if (kv_idx >= seq_ke(q_idx))
                        continue;
                    if constexpr (kIsPaged)
                        return true;
                    else if (seq_ks(q_idx) < kv_end)
                        return true;
                }
                return false;
            };
            asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(weight_stage_idx));
            copy_gm_to_ub(ub_weights[weight_stage_idx].ptr(), weights.index(q_base, 0).ptr(), num_q_tokens_in_block,
                          kNumHeads, weights.stride_outer * sizeof(bfloat16_t),
                          asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
            asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(weight_stage_idx));
            asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(weight_stage_idx));
            mqa_logits_normalize_weights<kNumQTokensPerBlock * kNumHeads>(
                ub_weights[weight_stage_idx].ptr(), ub_weight_fp32.ptr(), num_q_tokens_in_block * kNumHeads);
            asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID1);
            asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID1);
            asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);

            for (uint32_t kv_split_idx = 0; kv_split_idx < num_kv_splits; ++kv_split_idx) {
                if constexpr (kIsPaged)
                    prefetch_sf_kv(kv_stage_idx);
                const uint32_t kv_idx = scheduler.get_kv_token_offset(kv_token_base, kv_split_idx);
                const uint32_t actual_kv = scheduler.get_num_kv_block_tokens(kv_token_base, kv_split_idx);
                const uint32_t issued_n = aligned(actual_kv, kNumVecElems);
                uint32_t reversed_pairs = 0;
                if constexpr (kIsPaged) {
                    const uint32_t num_pages = ceil_div(actual_kv, kPageSize);
                    for (uint32_t compact_page = 0; compact_page + 1 < num_pages; compact_page += 2) {
                        const uint32_t physical_page = scheduler.get_physical_page(kv_token_base, kv_split_idx, compact_page);
                        const uint32_t partner_physical_page = scheduler.get_physical_page(kv_token_base, kv_split_idx, compact_page + 1);
                        reversed_pairs |= static_cast<uint32_t>(physical_page > partner_physical_page)
                                          << (compact_page / 2);
                    }
                }
                const uint32_t owner_offset = num_qh_tiles_in_block & kv_split_idx & 1;
                for (uint32_t qh_tile_idx = sub_id ^ owner_offset; qh_tile_idx < num_qh_tiles_in_block; qh_tile_idx += 2) {
                    const uint32_t qh_base = qh_tile_idx * MAD_M;
                    const uint32_t q_tile_base = qh_base / kNumHeads;
                    // Mirror the AIC's skip: run only when a row window overlaps this split
                    if (!is_tile_active(q_tile_base, kv_idx, kv_idx + actual_kv))
                        continue;
                    const uint32_t accum_stage_idx = ((kv_split_idx * num_qh_tiles_in_block + qh_tile_idx) / 2) % kNumAccumStages;
                    wait_intra_block(PIPE_V, static_cast<uint8_t>(sub_id), static_cast<uint8_t>(accum_stage_idx));
                    asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(logits_stage_idx));
                    const auto ub_logits_stage = ub_logits[logits_stage_idx];
                    auto score = ub_accum[accum_stage_idx].ptr();
                    auto weight = ub_weights[weight_stage_idx].ptr();
                    for (uint32_t q_local = 0; q_local < kNumQTokensPerTile;) {
                        const uint32_t q_idx = q_tile_base + q_local;
                        if (q_idx >= num_q_tokens_in_block)
                            break;
                        auto line = ub_logits_stage.ptr() + q_local * kSplitKV;
                        q_local += mqa_logits_reduce_queries<kPageSize, kNumQTokensPerTile, kNumHeads, kSplitKV>(score, weight, line, q_local, q_idx,
                                                                                                                 num_q_tokens_in_block, issued_n, reversed_pairs);
                    }
                    // Release accum on PIPE_V: V-pipe order guarantees it runs after the reduce
                    // that consumed ub_accum, so no extra V->MTE3 done-fence is needed.
                    set_intra_block(PIPE_V, static_cast<uint8_t>(sub_id), static_cast<uint8_t>(accum_stage_idx));
                    if constexpr (kEmitBlockMax) {
                        for (uint32_t q_store = 0; q_store < kNumQTokensPerTile; ++q_store) {
                            const uint32_t q_in_block = q_tile_base + q_store;
                            if (q_in_block >= num_q_tokens_in_block)
                                break;
                            const uint32_t ke = seq_ke(q_in_block);
                            if (kv_idx >= ke)
                                continue;
                            const uint32_t valid_tokens = min(actual_kv, ke - kv_idx);
                            vf_mqa_logits_block_max(
                                ub_block_scores[logits_stage_idx].ptr() + q_store * (kSplitKV / 8),
                                ub_logits_stage.ptr() + q_store * kSplitKV,
                                ub_block_scratch.ptr(),
                                valid_tokens, kv_idx / 8, (ke - 1) / 8);
                        }
                    }
                    asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(logits_stage_idx));

                    // Store current logits directly.
                    // MTE3 needs a 32B-aligned UB source, so the unaligned head of a
                    // row range is staged through the aligned head scratch first.
                    asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(logits_stage_idx));
                    for (uint32_t q_store = 0; q_store < kNumQTokensPerTile; ++q_store) {
                        const uint32_t q_in_block = q_tile_base + q_store;
                        if (q_in_block >= num_q_tokens_in_block)
                            break;
                        const uint32_t row = q_base + q_in_block;
                        const uint32_t ks = seq_ks(q_in_block);
                        const uint32_t ke = seq_ke(q_in_block);
                        const uint32_t store_begin = max(kv_idx, ks);
                        const uint32_t store_end = min(kv_idx + actual_kv, ke);
                        if (store_begin >= store_end)
                            continue;
                        const uint32_t dst_col = store_begin - ks;
                        const auto line = ub_logits_stage.ptr() + q_store * kSplitKV;
                        mqa_logits_store<kNumLogitsStages>(logits.index(row, dst_col).ptr(),
                                                           line + store_begin - kv_idx, ub_logits_head.ptr(),
                                                           store_end - store_begin);
                        if constexpr (kEmitBlockMax) {
                            const uint32_t num_block_bytes = ceil_div(store_end - store_begin, 8u) * sizeof(bfloat16_t);
                            asc_copy_ub2gm_align(block_scores.index(row, dst_col / 8).ptr(),
                                ub_block_scores[logits_stage_idx].ptr() + q_store * (kSplitKV / 8),
                                1, num_block_bytes, asc_store_l2_cache_mode::NOTALLOC_CLEAN,
                                num_block_bytes, num_block_bytes);
                        }
                    }
                    asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(logits_stage_idx));
                    logits_stage_idx = (logits_stage_idx + 1) % kNumLogitsStages;
                }
                if constexpr (kIsPaged)
                    publish_sf_kv(kv_stage_idx);
                kv_stage_idx = (kv_stage_idx + 1) % kNumKVStages;
            }
            asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(weight_stage_idx));
            weight_stage_idx = (weight_stage_idx + 1) % kNumWeightStages;
        }
    }
}

} // namespace deep_gemm

namespace {
template <uint32_t kPageRows, bool kEmitBlockMax>
__aicore__ inline void score_pages(__gm__ int64_t* args, uint32_t active,
                                  uint32_t core_id, uint32_t subblock_id) {
    using namespace deep_gemm;
    auto key = reinterpret_cast<__gm__ Tensor*>(args[3]);
    auto scale = reinterpret_cast<__gm__ Tensor*>(args[4]);
    auto table = reinterpret_cast<__gm__ Tensor*>(args[5]);
    auto output = reinterpret_cast<__gm__ Tensor*>(args[9]);
    constexpr uint32_t heads = 32, dim = 128, split = 512, mad_m = 64;
    const auto make_scheduler = [&](uint32_t id) __aicore__ {
        return PagedMQALogitsScheduler<8 * mad_m / heads, split, kPageRows, heads>(
            id, active, data<uint32_t>(args, 7), data<uint32_t>(args, 6),
            data<uint32_t>(args, 8), data<uint32_t>(args, 5), table->strides[0],
            key->strides[0], scale->strides[0]);
    };
    const gm_ptr<uint8_t, Major::K> q(dim / 2, reinterpret_cast<uintptr_t>(data<uint8_t>(args, 0)));
    const gm_ptr<uint8_t, Major::K> kv(dim / 2, reinterpret_cast<uintptr_t>(data<uint8_t>(args, 3)));
    const gm_ptr<bfloat16_t, Major::K> weights(heads, reinterpret_cast<uintptr_t>(data<bfloat16_t>(args, 2)));
    const gm_ptr<bfloat16_t, Major::K> logits(output->strides[0], reinterpret_cast<uintptr_t>(data<bfloat16_t>(args, 9)));
    const auto block_output = kEmitBlockMax ? reinterpret_cast<__gm__ Tensor*>(args[10]) : nullptr;
    const gm_ptr<bfloat16_t, Major::K> block_scores(
        kEmitBlockMax ? block_output->strides[0] : 0,
        kEmitBlockMax ? reinterpret_cast<uintptr_t>(data<bfloat16_t>(args, 10)) : 0);
    mqa_logits_core_impl<true, heads, dim, split, mad_m, 2, 2, 4, 3, 3, kPageRows, false, kEmitBlockMax>(
        q, kv, reinterpret_cast<__gm__ int16_t*>(data<uint8_t>(args, 1)),
        reinterpret_cast<__gm__ int16_t*>(data<uint8_t>(args, 4)),
        weights, logits, block_scores, make_scheduler, core_id, subblock_id);
}
}

template <bool kEmitBlockMax>
static __aicore__ __attribute__((noinline)) void score(__gm__ int64_t* args) {
    using namespace deep_gemm;
    auto key = reinterpret_cast<__gm__ Tensor*>(args[3]);
    const uint32_t active = args[kEmitBlockMax ? 12 : 10];
    const uint32_t core_id = get_block_idx(args);
    uint32_t subblock_id = 0;
#if defined(__DAV_VEC__)
    subblock_id = get_sub_block_id(args);
#endif
    asc_sync_pipe(PIPE_ALL);
#if defined(__DAV_CUBE__)
    asc_sync_intra_arrive(PIPE_FIX, 8);
    asc_sync_intra_arrive(PIPE_FIX, 24);
    asc_sync_intra_wait(PIPE_FIX, 9);
    asc_sync_intra_wait(PIPE_FIX, 25);
    asc_sync_notify(PIPE_FIX, PIPE_MTE2, EVENT_ID7);
    asc_sync_wait(PIPE_FIX, PIPE_MTE2, EVENT_ID7);
#elif defined(__DAV_VEC__)
    asc_sync_intra_wait(PIPE_V, 8);
    asc_sync_intra_arrive(PIPE_V, 9);
    asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID7);
    asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID7);
#endif
    const uint64_t saved_ctrl = get_ctrl();
    asc_init();
    if (key->shapes[1] == 64) score_pages<64, kEmitBlockMax>(args, active, core_id, subblock_id);
    else score_pages<128, kEmitBlockMax>(args, active, core_id, subblock_id);
    // Consume free pipeline slots before the persistent runtime reuses the core.
#if defined(__DAV_CUBE__)
    wait_flags<PIPE_M, PIPE_MTE1, 2>();
    wait_flags<PIPE_MTE1, PIPE_MTE2, 6>();
    for (uint32_t lane = 0; lane < 2; ++lane)
        for (uint32_t stage = 0; stage < 3; ++stage)
            wait_intra_block(PIPE_FIX, lane, stage);
#elif defined(__DAV_VEC__)
    wait_flags<PIPE_MTE3, PIPE_V, 4>();
    wait_flags<PIPE_V, PIPE_MTE2, 2>();
    wait_flags<PIPE_MTE3, PIPE_MTE2, 2, 2>();
    for (uint32_t stage = 0; stage < 4; ++stage)
        if (subblock_id == ((stage ^ 1u) & 1u))
            wait_intra_block(PIPE_MTE3, subblock_id, 3 + stage);
#endif
    asc_sync();
    set_ctrl(saved_ctrl);
}

#if !defined(PREFILL_FP32_HEAD_SUM)
// DeepGEMM-Ascend: fd5d22d8 (paged_sparse_mqa_logits)
// === DeepGEMM layout/sparse_mqa_logits.hpp ===


// Row IDs always refer to private MLA pages. Only the first sparse scorer
// translates the source addresses used to produce the compact NZ buffer.
template <uint32_t Rows>
struct SparseInput {
    __gm__ uint32_t* native_of_target;
    uint64_t raw;
    uint64_t stride;
    struct Ref {
        uint64_t key;
        uint64_t scale;
        bool native;
    };

    __aicore__ Ref resolve(uint32_t token, uint64_t k, uint64_t s, uint64_t dk, uint64_t ds) const {
        const uint32_t page = token / Rows;
        const uint32_t row = token % Rows;
        const uint32_t src = native_of_target[page];
        if (src != 0) {
            const uint64_t base = raw + src * stride;
            return {base + Rows * 320u + row * 64u, base + Rows * 384u + row * 4u, true};
        }
        return {k + page * dk + row * 64u, s + page * ds + row * 4u, false};
    }
    __aicore__ bool paired(Ref a, Ref b, uint64_t first, uint64_t second) const {
        // Preserve the order chosen by the original private-page plan.
        return a.native == b.native && second > first && second - first < (1ull << 40);
    }
};

namespace deep_gemm::layout::sparse_mqa {

inline constexpr uint32_t kNumMaxHeads = 32;
inline constexpr uint32_t kHeadDim = 128;
inline constexpr uint32_t kBlockQ = 4;
inline constexpr uint64_t kMetadataAlignmentBytes = 512;
inline constexpr uint32_t kSparseSFBytes = kHeadDim / MX_SF_DIVISOR * sizeof(int16_t);
inline constexpr uint32_t kSparseUBBytes = 216 * 1024;  // Usable sparse-kernel UB budget.

// Maximum KV tokens processed per split.
__aicore__ constexpr uint32_t get_split_kv(bool is_paged, bool is_fp4 = false) {
    return is_paged && !is_fp4 ? 256 : 512;
}

} // namespace deep_gemm::layout::sparse_mqa

namespace deep_gemm::layout::sparse_mqa_logits {

using namespace sparse_mqa;
inline constexpr uint32_t kNumMetadataThreads = 512;
inline constexpr uint32_t kNumQueriesPerMMA = 2;
inline constexpr uint32_t kNumMMAsPerQBlock = kBlockQ / kNumQueriesPerMMA;
inline constexpr uint32_t kSplitKV = get_split_kv(false);

// Runtime layout header; byte offsets are relative to the metadata tensor base.
struct MetadataHeader {
    uint32_t num_max_sparse_blocks;
    uint64_t physical_blocks_offset, kv_split_outputs_offset, schedule_offset;
};
static_assert(sizeof(MetadataHeader) == 32);
static_assert(sizeof(MetadataHeader) <= kMetadataAlignmentBytes);

struct QBlockHeader {
    uint32_t num_merged_kv_blocks;
    uint32_t num_q_block_queries;
};

struct QBlockSplitKVOutputInfo {
    // Low 16 bits: output begin; high 16 bits: token count.
    uint32_t output_ranges[kBlockQ];
    struct {
        uint32_t lo;
        uint32_t hi;
    } masks[kBlockQ];
};

struct ScheduleBoundary {
    uint32_t query_begin, kv_split_begin;
};
static_assert(sizeof(ScheduleBoundary) == 2 * sizeof(uint32_t));
static_assert(alignof(ScheduleBoundary) == alignof(uint32_t));
static_assert(offsetof(ScheduleBoundary, kv_split_begin) == sizeof(uint32_t));

static_assert(sizeof(QBlockHeader) == 8);
static_assert(sizeof(QBlockSplitKVOutputInfo) == 48);

inline constexpr uint32_t kQBlockHeaderWords = sizeof(QBlockHeader) / sizeof(uint32_t);

} // namespace deep_gemm::layout::sparse_mqa_logits

namespace deep_gemm::layout::paged_sparse_mqa_logits {

using namespace sparse_mqa;
inline constexpr uint32_t kMaxOutputTokens = 16384;
inline constexpr uint32_t kNumBuckets = 1u << kBlockQ;
inline constexpr uint32_t kCompactPageTokens = 64;
// A QBlock may page-pad each bucket; reserve spare physical block slots for the union.
inline constexpr uint32_t kPhysicalBlockSlack = 32;

__aicore__ constexpr uint32_t get_max_kv_splits_per_q_block(uint32_t num_max_sparse_blocks, uint32_t sparse_block_kv, uint32_t split_kv) {
    const uint32_t kv_split_blocks = split_kv / sparse_block_kv;
    return (kBlockQ * num_max_sparse_blocks + kv_split_blocks - 1) / kv_split_blocks + kNumBuckets - 1;
}

// At most one extra bucket set per core boundary.
__aicore__ constexpr uint32_t get_boundary_blocks(uint32_t sparse_block_kv) {
    return kNumBuckets * (kCompactPageTokens / sparse_block_kv);
}

// Prepare-only scratch; not part of the persistent metadata.
struct QBlockStats {
    uint32_t num_q_block_queries, cost;
    uint32_t packed_block_counts[2];
};

static_assert(sizeof(QBlockStats) == 4 * sizeof(uint32_t));

// Each AIV writes its final descriptor range; a core consumes its two ranges in order.
struct SplitKVRange {
    uint32_t begin, end;
};
static_assert(sizeof(SplitKVRange) == 2 * sizeof(uint32_t));

// One KV split and the output mapping for each of its two query pairs.
struct SplitKV {
    uint32_t compact_page_idx, control, query_begin, num_q_block_kv_splits;
    uint32_t map_begins[2];
    uint32_t output_ranges[kBlockQ];  // Per core/QBlock interval: low 16 bits: token begin; high 16 bits: token count.

    static constexpr uint32_t kNumBlocksShift = 4;
    static constexpr uint32_t kNumQBlockQueriesShift = 11;
    static constexpr uint32_t kQBlockBegin = 1u << 14;
    static constexpr uint32_t kQBlockEnd = 1u << 15;

    __aicore__ static uint32_t query_mask(uint32_t control, uint32_t pair_idx) { return (control >> (2 * pair_idx)) & 3u; }
    __aicore__ static uint32_t num_blocks(uint32_t control) { return (control >> kNumBlocksShift) & 127u; }
    __aicore__ static uint32_t num_q_block_queries(uint32_t control) { return (control >> kNumQBlockQueriesShift) & 7u; }
};

inline constexpr uint32_t kSplitKVWords = sizeof(SplitKV) / sizeof(uint32_t);
static_assert(sizeof(SplitKV) == 10 * sizeof(uint32_t));

} // namespace deep_gemm::layout::paged_sparse_mqa_logits

// === DeepGEMM simd/sparse_mqa_logits.hpp ===


namespace deep_gemm {

using namespace __cce_simd;

// Gather one 32-byte DATA fragment per token; offsets are in uint32_t words.
// With F words per fragment and D words per token, lane i = t*F + r reads
//   indices[i] = t*D + r, 0 <= r < F.
template <uint32_t kDataStrideWords>
__simd_callee__ inline void sparse_mqa_logits_make_data_indices(vector_uint32_t& indices) {
    const auto mask = asc_create_mask_b32(PAT_ALL);
    constexpr uint32_t kFragmentWords = 32 / sizeof(uint32_t);
    vector_uint32_t lane, row, column, bits;
    asc_arange(reinterpret_cast<vector_int32_t&>(lane), 0);
    asc_shiftright_scalar(row, lane, __builtin_ctz(kFragmentWords), mask);
    asc_duplicate_scalar(bits, kFragmentWords - 1);
    asc_and(column, lane, bits, mask);
    asc_mul_scalar(row, row, kDataStrideWords, mask);
    asc_add(indices, row, column, mask);
}

// Transpose token-major scales x[token, pair] to y[group, pair, token within group]:
//   y[g, p, r] = x[g*G + r, p], 0 <= r < G, 0 <= p < 2.
// G = 16 tokens per group; each token has two uint16_t scale fields.
__simd_callee__ inline void sparse_mqa_logits_make_sf_indices(vector_uint16_t& indices) {
    const auto mask = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t lane, row, pair, bits;
    asc_arange(reinterpret_cast<vector_int16_t&>(lane), static_cast<int16_t>(0));
    asc_duplicate_scalar(bits, static_cast<uint16_t>(FRAC_MN - 1));
    asc_and(row, lane, bits, mask);
    asc_shiftright_scalar(pair, lane, __builtin_ctz(2 * FRAC_MN), mask);
    asc_shiftleft_scalar(pair, pair, __builtin_ctz(FRAC_MN), mask);
    asc_add(row, row, pair, mask);
    asc_shiftright_scalar(pair, lane, __builtin_ctz(FRAC_MN), mask);
    asc_duplicate_scalar(bits, static_cast<uint16_t>(1));
    asc_and(pair, pair, bits, mask);
    asc_shiftleft_scalar(row, row, 1, mask);
    asc_add(indices, row, pair, mask);
}

template <
    uint32_t kSparseBlockKV, uint32_t kNumElems, uint32_t kNumHeads, uint32_t kLogitsStride,
    uint32_t kNumQueries, bool kMappedOutput, bool kIsFP4, bool kConvert
>
__simd_callee__ inline void sparse_mqa_logits_reduce(
    __ubuf__ bfloat16_t* score, __ubuf__ bfloat16_t* weights, __ubuf__ bfloat16_t* logits,
    uint32_t mask0_lo, uint32_t mask0_hi, uint32_t mask1_lo, uint32_t mask1_hi,
    __ubuf__ uint32_t* data_src, __ubuf__ uint32_t* data_dst, __ubuf__ uint16_t* sf_dst,
    __ubuf__ uint16_t* mapping, uint32_t map_begin0, uint32_t map_begin1,
    uint32_t num_selected_blocks0, uint32_t num_selected_blocks1, uint32_t output_begin0 = 0, uint32_t output_begin1 = 0
) {
    constexpr uint32_t kHeadPitch = aligned(kNumHeads, FRAC_MN);
    constexpr uint32_t kNumVecElems = asc_get_vf_len() / sizeof(bfloat16_t);
    constexpr uint32_t kNumVecRegs = kNumElems / kNumVecElems;
    constexpr uint32_t kBlocksPerVector = kNumVecElems / kSparseBlockKV;
    static_assert((kSparseBlockKV == 8 || kSparseBlockKV == 16) && (kNumQueries == 1 || kNumQueries == 2));
    static_assert(!kMappedOutput || !kConvert);
    // For query q and token t, reduce scores s with weights w over H heads:
    //   a[0] = 0; a[h+1] = mula_bf16(a[h], s[q, h, t], w[q, h]); sum[q, t] = a[H].
    // s is already ReLU'ed by FIX; mula_bf16 produces a BF16 result at every step.
    // Interleaved KV conversion does not change the head order.
    const auto all = asc_create_mask_b16(PAT_ALL);
    vector_bfloat16_t sum[kNumVecRegs][kNumQueries];
    #pragma unroll
    for (uint32_t vec_idx = 0; vec_idx < kNumVecRegs; ++ vec_idx) {
        #pragma unroll
        for (uint32_t q_idx = 0; q_idx < kNumQueries; ++ q_idx)
            asc_duplicate_scalar(sum[vec_idx][q_idx], static_cast<bfloat16_t>(0), all);
    }
    vector_int16_t lane, block_lane;
    asc_arange(lane, static_cast<int16_t>(0));
    asc_shiftright_scalar(block_lane, lane, __builtin_ctz(kSparseBlockKV), all);
    vector_uint16_t one, block_bits;
    if constexpr (!kMappedOutput) {
        asc_duplicate_scalar(one, static_cast<uint16_t>(1));
        asc_shiftleft(block_bits, one, block_lane, all);
    }
    constexpr uint32_t kDataBytes = layout::sparse_mqa_logits::kHeadDim / (kIsFP4 ? 2 : 1);
    constexpr uint32_t kDataWords = kDataBytes / sizeof(uint32_t);
    constexpr uint32_t kFragmentWords = 32 / sizeof(uint32_t);
    constexpr uint32_t kRowsPerVector = sizeof(vector_uint32_t) / 32;
    constexpr uint32_t kNumConvertRows = layout::sparse_mqa_logits::kSplitKV / 2;
    constexpr uint32_t kNZRowStride = kNumConvertRows + 1;
    vector_uint32_t convert_indices;
    vector_uint16_t sf_indices;
    const auto all32 = asc_create_mask_b32(PAT_ALL);
    if constexpr (kConvert) {
        static_assert(kNumConvertRows == kLogitsStride / 2);
        sparse_mqa_logits_make_data_indices<kDataWords>(convert_indices);
        sparse_mqa_logits_make_sf_indices(sf_indices);
    }
    auto score_ptr0 = score;
    auto score_ptr1 = score + kHeadPitch * kNumElems;
    auto weight_ptr0 = weights;
    auto weight_ptr1 = weights + (kMappedOutput ? kNumHeads : kHeadPitch);
    constexpr uint32_t kHeadsPerSF = kConvert ? sizeof(vector_uint16_t) / 4 / kRowsPerVector : kNumHeads;
    // Convert half a KV split regardless of the number of reduced heads.
    constexpr uint32_t kNumHeadSteps = kConvert ? kNumConvertRows / kRowsPerVector : kNumHeads;
    #pragma unroll (kNumHeadSteps > kNumHeads ? kNumHeadSteps / kHeadsPerSF : 1)
    for (uint32_t head_begin = 0; head_begin < kNumHeadSteps; head_begin += kHeadsPerSF) {
        #pragma unroll 2
        for (uint32_t head_idx = head_begin; head_idx < head_begin + kHeadsPerSF; ++ head_idx) {
            if constexpr (kConvert) {
                #pragma unroll
                for (uint32_t frag_idx = 0; frag_idx < kDataWords / kFragmentWords; ++ frag_idx) {
                    const uint32_t row_idx = head_idx * kRowsPerVector;
                    vector_uint32_t values;
                    asc_gather(values, data_src + row_idx * kDataWords + frag_idx * kFragmentWords, convert_indices, all32);
                    asc_storealign(data_dst + (frag_idx * kNZRowStride + row_idx) * kFragmentWords, values, all32);
                }
            }
            if (kNumHeadSteps == kNumHeads || head_idx < kNumHeads) {
                vector_bfloat16_t weight0, weight1;
                asc_loadalign_brc_postupdate(weight0, weight_ptr0, 1);
                if constexpr (kNumQueries == 2)
                    asc_loadalign_brc_postupdate(weight1, weight_ptr1, 1);
                #pragma unroll
                for (uint32_t vec_idx = 0; vec_idx < kNumVecRegs; ++ vec_idx) {
                    vector_bfloat16_t value0;
                    asc_loadalign_postupdate(value0, score_ptr0, kNumVecElems);
                    asc_mula(sum[vec_idx][0], value0, weight0, all);
                }
                if constexpr (kNumQueries == 2) {
                    #pragma unroll
                    for (uint32_t vec_idx = 0; vec_idx < kNumVecRegs; ++ vec_idx) {
                        vector_bfloat16_t value1;
                        asc_loadalign_postupdate(value1, score_ptr1, kNumVecElems);
                        asc_mula(sum[vec_idx][1], value1, weight1, all);
                    }
                }
            }
        }
        if constexpr (kConvert) {
            const uint32_t row_idx = head_begin * kRowsPerVector;
            vector_uint16_t values;
            auto* sf_src = reinterpret_cast<__ubuf__ uint16_t*>(data_src + kNumConvertRows * kDataWords) + row_idx * 2;
            asc_gather(values, sf_src, sf_indices, all);
            asc_storealign(sf_dst + row_idx * 2, values, all);
        }
    }
    // For one query, view reduced values x and output y as [block, token within block].
    // Mask m[b] is 1 iff this query selects source block b:
    //   y[sum_{j < b} m[j], r] = x[b, r], for m[b] = 1.
    // Mapping p[b] gives source block b's position in the original sparse list:
    //   y[p[b], r] = x[b, r], for valid source blocks and output positions.
    #pragma unroll
    for (uint32_t q_idx = 0; q_idx < kNumQueries; ++ q_idx) {
        const uint32_t mask_lo = q_idx ? mask1_lo : mask0_lo;
        const uint32_t mask_hi = q_idx ? mask1_hi : mask0_hi;
        auto query_logits = logits + q_idx * kLogitsStride;
        vector_store_unalign store_desc;
        vector_uint16_t output_mapping;
        const uint32_t map_begin = q_idx ? map_begin1 : map_begin0;
        if constexpr (kMappedOutput)
            asc_loadalign(output_mapping, mapping + (map_begin & ~15u));
        else
            asc_squeeze_and_storeunalign_init();
        #pragma unroll
        for (uint32_t vec_idx = 0; vec_idx < kNumVecRegs; ++ vec_idx) {
            auto value = sum[vec_idx][q_idx];
            const uint32_t block_idx = vec_idx * kBlocksPerVector;
            vector_bool mask;
            if constexpr (kMappedOutput) {
                vector_uint16_t indices, output_block_idx, token_lane, bits;
                asc_add_scalar(indices, reinterpret_cast<vector_uint16_t&>(block_lane), static_cast<uint16_t>(block_idx), all);
                asc_lt_scalar(mask, indices, static_cast<uint16_t>(q_idx == 0 ? num_selected_blocks0 : num_selected_blocks1), all);
                asc_add_scalar(indices, indices, static_cast<uint16_t>(map_begin & 15u), all);
                asc_gather(output_block_idx, output_mapping, indices);
                asc_shiftleft_scalar(indices, output_block_idx, __builtin_ctz(kSparseBlockKV), all);
                asc_duplicate_scalar(bits, static_cast<uint16_t>(kSparseBlockKV - 1));
                asc_and(token_lane, reinterpret_cast<vector_uint16_t&>(lane), bits, all);
                asc_add(indices, indices, token_lane, all);
                asc_add_scalar(indices, indices, static_cast<uint16_t>(0u - (q_idx ? output_begin1 : output_begin0)), all);
                vector_bool valid;
                asc_lt_scalar(valid, indices, static_cast<uint16_t>(kLogitsStride), mask);
                asc_scatter(query_logits, value, indices, valid);
            } else {
                const uint32_t selected = block_idx < 32 ? mask_lo : mask_hi;
                vector_uint16_t selected_bits;
                asc_duplicate_scalar(selected_bits, static_cast<uint16_t>(selected >> (block_idx % 32)));
                asc_and(selected_bits, selected_bits, block_bits, all);
                asc_ne_scalar(mask, selected_bits, static_cast<uint16_t>(0), all);
                vector_bfloat16_t packed;
                asc_squeeze_and_storeunalign(query_logits, packed, store_desc, value, mask);
            }
        }
        if constexpr (!kMappedOutput)
            asc_squeeze_and_storeunalign_finalize(query_logits, store_desc);
    }
}

template <uint32_t kSparseBlockKV, uint32_t kNumElems, uint32_t kNumHeads, uint32_t kNumQueries, bool kIsFP4, bool kConvert>
__simd_vf__ inline void vf_sparse_mqa_logits_reduce_select(
    __ubuf__ bfloat16_t* score, __ubuf__ bfloat16_t* weights, __ubuf__ bfloat16_t* logits,
    uint32_t mask0_lo, uint32_t mask0_hi, uint32_t mask1_lo, uint32_t mask1_hi,
    __ubuf__ uint32_t* data_src, __ubuf__ uint32_t* data_dst, __ubuf__ uint16_t* sf_dst
) {
    sparse_mqa_logits_reduce<kSparseBlockKV, kNumElems, kNumHeads, layout::sparse_mqa_logits::kSplitKV, kNumQueries, false, kIsFP4, kConvert>(
        score, weights, logits, mask0_lo, mask0_hi, mask1_lo, mask1_hi, data_src, data_dst, sf_dst, nullptr, 0, 0, 0, 0);
}

template <uint32_t kSparseBlockKV, uint32_t kNumElems, uint32_t kNumHeads, uint32_t kNumQueries>
__simd_vf__ inline void vf_sparse_mqa_logits_reduce_scatter(
    __ubuf__ bfloat16_t* score, __ubuf__ bfloat16_t* weights, __ubuf__ bfloat16_t* logits,
    __ubuf__ uint16_t* mapping, uint32_t map_begin0, uint32_t map_begin1,
    uint32_t num_selected_blocks0, uint32_t num_selected_blocks1, uint32_t output_begin0, uint32_t output_begin1
) {
    sparse_mqa_logits_reduce<kSparseBlockKV, kNumElems, kNumHeads, layout::paged_sparse_mqa_logits::kMaxOutputTokens, kNumQueries, true, false, false>(
        score, weights, logits, 0, 0, 0, 0, nullptr, nullptr, nullptr,
        mapping, map_begin0, map_begin1, num_selected_blocks0, num_selected_blocks1, output_begin0, output_begin1);
}

// View token-major DATA as [token t, fragment f, word r within fragment]; convert to NZ:
//   data_dst[f, t, r] = data_src[t, f, r].
// Each fragment is 32 bytes; the NZ token axis includes row padding.
// FP4/FP8 bits are unchanged. SF follows the scale transpose above.
template <uint32_t kNZRowStride, bool kIsFP4>
__simd_vf__ inline void vf_sparse_mqa_logits_convert_kv(
    __ubuf__ uint32_t* data_src, __ubuf__ uint32_t* data_dst, __ubuf__ uint16_t* sf_dst,
    __ubuf__ uint16_t* sf_src, uint32_t num_rows
) {
    const uint32_t num_data_rows = (num_rows + 127u) & ~127u, num_sf_rows = (num_rows + 15u) & ~15u;
    constexpr uint32_t kDataBytes = layout::sparse_mqa_logits::kHeadDim / (kIsFP4 ? 2 : 1);
    constexpr uint32_t kDataWords = kDataBytes / sizeof(uint32_t);
    constexpr uint32_t kFragmentWords = 32 / sizeof(uint32_t);
    constexpr uint32_t kRowsPerVector = sizeof(vector_uint32_t) / 32;
    const auto all32 = asc_create_mask_b32(PAT_ALL);
    if constexpr (kIsFP4) {
        vector_uint32_t lane, pair, word, token, bits, indices;
        asc_arange(reinterpret_cast<vector_int32_t&>(lane), 0);
        asc_duplicate_scalar(bits, 1);
        asc_and(pair, lane, bits, all32);
        asc_shiftleft_scalar(pair, pair, 3, all32);
        asc_shiftright_scalar(word, lane, 1, all32);
        asc_duplicate_scalar(bits, 7);
        asc_and(word, word, bits, all32);
        asc_shiftright_scalar(token, lane, 4, all32);
        asc_shiftleft_scalar(token, token, 4, all32);
        asc_add(indices, token, word, all32);
        asc_add(indices, indices, pair, all32);
        for (uint32_t row_idx = 0; row_idx < num_data_rows; row_idx += kRowsPerVector) {
            vector_uint32_t first, second, paired_first, paired_second, lo, hi;
            asc_loadalign(first, data_src + row_idx * kDataWords);
            asc_loadalign(second, data_src + row_idx * kDataWords + sizeof(vector_uint32_t) / sizeof(uint32_t));
            asc_gather(paired_first, first, indices);
            asc_gather(paired_second, second, indices);
            asc_deintlv(lo, hi, paired_first, paired_second);
            asc_storealign(data_dst + row_idx * kFragmentWords, lo, all32);
            asc_storealign(data_dst + (kNZRowStride + row_idx) * kFragmentWords, hi, all32);
        }
    } else {
        vector_uint32_t indices;
        sparse_mqa_logits_make_data_indices<kDataWords>(indices);
        #pragma unroll
        for (uint32_t frag_idx = 0; frag_idx < kDataWords / kFragmentWords; ++ frag_idx) {
            for (uint32_t row_idx = 0; row_idx < num_data_rows; row_idx += kRowsPerVector) {
                vector_uint32_t values;
                asc_gather(values, data_src + row_idx * kDataWords + frag_idx * kFragmentWords, indices, all32);
                asc_storealign(data_dst + (frag_idx * kNZRowStride + row_idx) * kFragmentWords, values, all32);
            }
        }
    }
    const auto all16 = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t sf_indices;
    sparse_mqa_logits_make_sf_indices(sf_indices);
    for (uint32_t row_idx = 0; row_idx < num_sf_rows; row_idx += sizeof(vector_uint16_t) / 4) {
        vector_uint16_t values;
        asc_gather(values, sf_src + row_idx * 2, sf_indices, all16);
        asc_storealign(sf_dst + row_idx * 2, values, all16);
    }
}

} // namespace deep_gemm


namespace deep_gemm {
using namespace __cce_simd;
using namespace layout::paged_sparse_mqa_logits;

#if defined(__DAV_VEC__)
__simd_vf__ inline void vf_scale_reindex_weights(__ubuf__ bfloat16_t* w) {
    const auto all = asc_create_mask_b16(PAT_ALL);
    vector_bfloat16_t raw, scale, out;
    asc_loadalign(raw, w);
    asc_duplicate_scalar(out, static_cast<bfloat16_t>(0.0f), all);
    asc_duplicate_scalar(scale, static_cast<bfloat16_t>(0.015625f), all);
    asc_mula(out, raw, scale, all);
    asc_storealign(w, out, all);
    asc_mem_bar(VST_VLD);
}

// Prefetch token-major DATA and separate SF pages into RAW UB buffers (pure MTE2, zero SIMT).
template <uint32_t kSplitKV, uint32_t kPageKV, bool kIsFP4, uint32_t kSparseBlockKV>
__aicore__ inline void paged_sparse_mqa_prefetch_kv_split(
    SparseInput<kPageKV> inputs, __gm__ uint8_t* raw_data, uint64_t data_page_stride,
    __gm__ uint8_t* raw_sf, uint64_t sf_page_stride,
    __gm__ uint32_t* physical_kv_token_starts, uint32_t page, uint32_t num_rows,
    __ubuf__ uint8_t* scratch, uint32_t chunk_begin, uint32_t chunk_end
) {
    constexpr uint32_t kDataBytes = kHeadDim / (kIsFP4 ? 2 : 1);
    constexpr uint32_t kRows = kSplitKV / 2, kTokenBytes = kDataBytes + kSparseSFBytes, kRawBytes = kRows * kTokenBytes;
    constexpr uint32_t kStageBytes = 2 * kRawBytes;
    static_assert(kPageKV == 64 || kPageKV == 128);
    const uint32_t num_chunks = ceil_div(num_rows, kRows);
    for (uint32_t block_idx = 0; chunk_begin == 0 && block_idx < num_rows / kSparseBlockKV;
         block_idx += kDCacheLineBytes / sizeof(uint32_t))
        asc_datacache_preload(
            reinterpret_cast<__gm__ uint64_t*>(physical_kv_token_starts + page * (kCompactPageTokens / kSparseBlockKV) + block_idx), 0);
    for (uint32_t chunk_idx = chunk_begin; chunk_idx < num_chunks && chunk_idx < chunk_end; ++chunk_idx) {
        const auto event = static_cast<event_t>(chunk_idx);
        auto raw = scratch + chunk_idx * kStageBytes;
        const uint32_t rows = min(kRows, num_rows - chunk_idx * kRows);
        asc_sync_wait(PIPE_V, PIPE_MTE2, event);
        for (uint32_t block_idx = 0; block_idx < rows / kSparseBlockKV; block_idx += 2) {
            const uint32_t offset = page * (kCompactPageTokens / kSparseBlockKV) + chunk_idx * (kRows / kSparseBlockKV) + block_idx;
            const uint32_t first = physical_kv_token_starts[offset], second = physical_kv_token_starts[offset + 1];
            if (first == 0xffffffffu)
                continue;

            const auto a = inputs.resolve(first, reinterpret_cast<uintptr_t>(raw_data),
                                           reinterpret_cast<uintptr_t>(raw_sf), data_page_stride, sf_page_stride);
            const bool valid = second != 0xffffffffu;
            auto b = a;
            if (valid) {
                b = inputs.resolve(second, reinterpret_cast<uintptr_t>(raw_data),
                                   reinterpret_cast<uintptr_t>(raw_sf), data_page_stride, sf_page_stride);
            }
            const auto move = [&](uint32_t bytes, uint64_t p, uint64_t q, __ubuf__ uint8_t* dst) __aicore__ {
                const uint32_t width = kSparseBlockKV * bytes;
                dst += block_idx * width;
                auto src = reinterpret_cast<__gm__ uint8_t*>(p);
                if (valid && inputs.paired(a, b, p, q)) {
                    copy_gm_to_ub(dst, src, 2, width, q - p, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
                    return;
                }
                copy_gm_to_ub(dst, src, 1, width, width, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
                if (valid) {
                    copy_gm_to_ub(dst + width, reinterpret_cast<__gm__ uint8_t*>(q), 1,
                                  width, width, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
                }
            };
            move(kDataBytes, a.key, b.key, raw);
            move(kSparseSFBytes, a.scale, b.scale, raw + kRows * kDataBytes);
        }
        asc_sync_notify(PIPE_MTE2, PIPE_V, event);
    }
}

template <uint32_t kSplitKV, bool kIsFP4>
__aicore__ inline void paged_sparse_mqa_publish_kv_split(
    __gm__ uint8_t* compact, uint32_t page, uint32_t num_rows, __ubuf__ uint8_t* scratch,
    __cbuf__ uint8_t* l1_data, __cbuf__ uint8_t* l1_sf
) {
    constexpr uint32_t kDataBytes = kHeadDim / (kIsFP4 ? 2 : 1);
    constexpr uint32_t kRows = kSplitKV / 2, kTokenBytes = kDataBytes + kSparseSFBytes, kRawBytes = kRows * kTokenBytes;
    constexpr uint32_t kStageBytes = 2 * kRawBytes;
    const uint32_t num_chunks = ceil_div(num_rows, kRows);
    for (uint32_t chunk_idx = 0; chunk_idx < num_chunks; ++chunk_idx) {
        const auto event = static_cast<event_t>(chunk_idx);
        const uint32_t begin = chunk_idx * kRows, rows = min(kRows, num_rows - begin);
        auto raw = scratch + chunk_idx * kStageBytes;
        auto data = raw + kRawBytes;
        auto scales = data + kRows * kDataBytes;
        asc_sync_wait(PIPE_MTE2, PIPE_V, event);
        asc_sync_wait(PIPE_MTE3, PIPE_V, event);
        vf_sparse_mqa_logits_convert_kv<kRows, kIsFP4>(
            reinterpret_cast<__ubuf__ uint32_t*>(raw),
            reinterpret_cast<__ubuf__ uint32_t*>(data), reinterpret_cast<__ubuf__ uint16_t*>(scales),
            reinterpret_cast<__ubuf__ uint16_t*>(raw + kRows * kDataBytes), rows);
        asc_sync_notify(PIPE_V, PIPE_MTE2, event);
        asc_sync_notify(PIPE_V, PIPE_MTE3, event);
        asc_sync_wait(PIPE_V, PIPE_MTE3, event);
        auto output = compact + static_cast<uint64_t>(page) * (kCompactPageTokens * kTokenBytes);
        asc_copy_ub2gm_align(output + num_rows * kDataBytes + begin * kSparseSFBytes, scales, 1,
                             rows * kSparseSFBytes, asc_store_l2_cache_mode::NOTALLOC_CLEAN,
                             rows * kSparseSFBytes, rows * kSparseSFBytes);
        asc_copy_ub2gm_align(output + begin * 32, data, kDataBytes / 32, rows * 32,
                             asc_store_l2_cache_mode::NOTALLOC_CLEAN, num_rows * 32, kRows * 32);
        for (uint32_t frag_idx = 0; frag_idx < kDataBytes / 32; ++frag_idx)
            asc_copy_ub2l1(l1_data + (frag_idx * kSplitKV + begin) * 32,
                           data + frag_idx * kRows * 32, aligned(rows, 128u) * 32);
        asc_copy_ub2l1(l1_sf + begin * kSparseSFBytes, scales, aligned(rows, 128u) * kSparseSFBytes);
        asc_sync_notify(PIPE_MTE3, PIPE_V, event);
    }
}
#endif

template <bool kFirst, bool kIsFP4, uint32_t kNumHeads, uint32_t kSparseBlockKV, uint32_t kPageKV>
__aicore__ inline void paged_sparse_mqa_logits_core(
    uint32_t core_id, uint32_t subblock_id,
    uint32_t weights_stride, uint32_t logits_stride,
    __gm__ uint8_t* q, __gm__ int16_t* sf_q,
    SparseInput<kPageKV> inputs, __gm__ uint8_t* raw_data, uint64_t data_page_stride,
    __gm__ uint8_t* raw_sf, uint64_t sf_page_stride,
    __gm__ uint8_t* compact, __gm__ bfloat16_t* weights, __gm__ bfloat16_t* logits,
    __gm__ uint32_t* physical_kv_token_starts, __gm__ uint16_t* mapping, __gm__ uint32_t* kv_splits
) {
    using qk_dtype_t = std::conditional_t<kIsFP4, float4_e2m1x2_t, float8_e4m3_t>;
    constexpr uint32_t kHeadPitch = (kNumHeads + 15) / 16 * 16;
    constexpr uint32_t kSplitKV = get_split_kv(true, kIsFP4);
    constexpr uint32_t kDataBytes = kIsFP4 ? 64 : 128, kTokenBytes = kDataBytes + kSparseSFBytes;
    static_assert(kNumHeads >= 4 && kNumHeads <= kNumMaxHeads && kNumHeads % 4 == 0);
    constexpr uint32_t kNumScoreStages = kFirst ? 1 : 2;
    constexpr uint32_t kNumKVStages = 6;
    constexpr uint32_t kPageBytes = kCompactPageTokens * kTokenBytes;
    constexpr uint32_t kKVStageBytes = kSplitKV * (kFirst ? kDataBytes : kTokenBytes);
    constexpr uint32_t kFinishFlag = kNumScoreStages + kNumKVStages;
    constexpr l1_ptr<qk_dtype_t> l1q(4 * kHeadPitch, kHeadDim);
    constexpr l1_ptr<qk_dtype_t> l1kv(kSplitKV, kHeadDim, l1q.offset(1));
    constexpr l1_ptr<int16_t> l1_sf_q(4 * kHeadPitch, 2, l1kv.addr + kNumKVStages * kKVStageBytes);
    constexpr l1_ptr<int16_t> l1_sf_kv(kFirst ? kSplitKV : 0, 2, l1_sf_q.offset(1));
    constexpr l1_ptr<qk_dtype_t> next_l1q(4 * kHeadPitch, kHeadDim, l1_sf_kv.offset(kNumKVStages));
    constexpr l1_ptr<int16_t> next_l1_sf_q(4 * kHeadPitch, 2, next_l1q.offset(1));
    static_assert(kFirst || next_l1_sf_q.offset(1) <= L1SizeBytes);
    constexpr l0a_ptr<qk_dtype_t> pair(2 * kHeadPitch, kHeadDim);
    constexpr l0a_ptr<qk_dtype_t> single(kHeadPitch, kHeadDim, pair.offset(2));
    constexpr l0b_ptr<qk_dtype_t> l0b(kSplitKV, kHeadDim);
    constexpr uint32_t kNumL0BStages = l0b.offset(2) <= L0BSizeBytes ? 2 : 1;
    constexpr l0c_ptr<float> l0c(2 * kHeadPitch, kSplitKV);
    constexpr ub_ptr<bfloat16_t> ub_score(2 * kHeadPitch, kSplitKV);
    constexpr ub_ptr<bfloat16_t> ub_weights(1, aligned(2 * kNumHeads, 128u), ub_score.offset(kNumScoreStages));
    constexpr ub_ptr<bfloat16_t> ub_q_block_logits(1, 2 * kMaxOutputTokens, ub_weights.offset(1));
    constexpr ub_ptr<uint16_t> ub_mapping(1, 2 * kMaxOutputTokens / kSparseBlockKV + 128, ub_q_block_logits.offset(1));
    constexpr ub_ptr<bfloat16_t> next_weights(1, aligned(2 * kNumHeads, 128u), ub_mapping.offset(1));
    constexpr ub_ptr<uint16_t> next_ub_mapping(1, 2 * kMaxOutputTokens / kSparseBlockKV + 128, next_weights.offset(1));
    static_assert(next_ub_mapping.offset(1) <= kSparseUBBytes);
    constexpr ub_ptr<uint8_t> ub_first_scratch(1, 2 * kSplitKV * kTokenBytes,
                                               kFirst ? next_ub_mapping.offset(1) : ub_mapping.offset(1));
    static_assert(!kFirst || ub_first_scratch.offset(1) <= kSparseUBBytes);
    static_assert(l1_sf_kv.offset(kNumKVStages) <= L1SizeBytes);
    static_assert(single.offset(4) <= L0ASizeBytes && l0c.offset(2) <= L0CSizeBytes);

    const auto ranges = reinterpret_cast<__gm__ SplitKVRange*>(kv_splits);
    const uint32_t first_begin = ranges[2 * core_id].begin, second_begin = ranges[2 * core_id + 1].begin;
    const uint32_t num_first_kv_splits = ranges[2 * core_id].end - first_begin;
    const uint64_t num_kv_splits = num_first_kv_splits + static_cast<uint64_t>(ranges[2 * core_id + 1].end - second_begin);
    const auto kv_split_records = reinterpret_cast<__gm__ SplitKV*>(ranges + 2 * kNumAICores);
    const auto get_kv_split = [&](uint64_t kv_split_idx) __aicore__ {
        return kv_split_records + (kv_split_idx < num_first_kv_splits ? first_begin + kv_split_idx : second_begin + kv_split_idx - num_first_kv_splits);
    };
#if defined(__DAV_CUBE__)
    asc_set_mmad_direction_n();
    set_flags<PIPE_M, PIPE_MTE1, kNumL0BStages>();
    if constexpr (!kFirst)
        set_flags<PIPE_MTE1, PIPE_MTE2, kNumKVStages, 2>();
    if constexpr (kFirst)
        for (uint32_t stage = 0; stage < kNumKVStages; ++stage)
            set_intra_block(PIPE_MTE1, (stage ^ 1u) & 1u, kNumScoreStages + stage);
    uint32_t l0c_stage_idx = 0, l0b_stage_idx = 0, kv_stage_idx = 0;
    uint32_t owner_stages[2] = {};
    uint32_t query_stage = 0;
    const auto prefetch_data = [&](uint64_t kv_split_idx) __aicore__ {
        if constexpr (!kFirst) {
            if (kv_split_idx >= num_kv_splits)
                return;
            const uint32_t stage = kv_split_idx % kNumKVStages;
            const auto record = get_kv_split(kv_split_idx);
            const uint32_t page = record->compact_page_idx, n = aligned(SplitKV::num_blocks(record->control) * kSparseBlockKV, kCompactPageTokens);
            const auto event = static_cast<event_t>(2 + stage);
            asc_sync_wait(PIPE_MTE1, PIPE_MTE2, event);
            asc_set_gm2l1_loop_size(1, 1);
            asc_set_gm2l1_loop1_stride(0, 0);
            asc_set_gm2l1_loop2_stride(0, 0);
            asc_copy_gm2l1_align(l1kv.offset_bytes(stage * kKVStageBytes).template ptr<uint8_t>(),
                                 compact + static_cast<uint64_t>(page) * kPageBytes, 1, n * kTokenBytes, 0, 0, false,
                                 asc_load_l2_cache_mode::NOTALLOC_KEEP, n * kTokenBytes, n * kTokenBytes);
            asc_sync_notify(PIPE_MTE2, PIPE_MTE1, event);
        }
    };
    const gm_ptr<int16_t> sf_q_t(2, reinterpret_cast<uintptr_t>(sf_q));
    const auto load_query = [&](uint32_t query_begin, uint32_t num_q_block_queries, auto dst_q, auto dst_sf) __aicore__ {
        if constexpr (kNumHeads == kHeadPitch) {
            copy_gm_to_l1(dst_q, gm_ptr<qk_dtype_t>(kDataBytes,
                                                    reinterpret_cast<uintptr_t>(q + static_cast<uint64_t>(query_begin) * kNumHeads * kDataBytes)), num_q_block_queries * kNumHeads, kHeadDim);
            copy_gm_to_l1_mx(dst_sf, sf_q_t.index(query_begin * kNumHeads, 0), num_q_block_queries * kNumHeads, 2);
        } else {
            for (uint32_t query = 0; query < num_q_block_queries; ++query) {
                const l1_ptr<qk_dtype_t> dst(4 * kHeadPitch, kHeadDim, dst_q.addr + query * kHeadPitch * 32);
                const l1_ptr<int16_t> sf(4 * kHeadPitch, 2, dst_sf.addr + query * kHeadPitch * 4);
                fill_mn_tail_block(dst, kNumHeads, kHeadPitch);
                copy_gm_to_l1(dst, gm_ptr<qk_dtype_t>(kDataBytes,
                                                      reinterpret_cast<uintptr_t>(q + static_cast<uint64_t>(query_begin + query) * kNumHeads * kDataBytes)), kNumHeads, kHeadDim);
                copy_gm_to_l1_mx(sf, sf_q_t.index((query_begin + query) * kNumHeads, 0), kNumHeads, 2);
            }
        }
    };
    const auto prefetch_query = [&](uint64_t kv_split_idx, uint32_t stage) __aicore__ {
        if constexpr (!kFirst) {
            if (kv_split_idx >= num_kv_splits)
                return;
            const auto kv_split = get_kv_split(kv_split_idx);
            const uint32_t query_begin = kv_split->query_begin, num_q_block_queries = SplitKV::num_q_block_queries(kv_split->control);
            const auto event = static_cast<event_t>(stage);
            asc_sync_wait(PIPE_MTE1, PIPE_MTE2, event);
            const auto dst_q = stage ? next_l1q : l1q;
            const auto dst_sf = stage ? next_l1_sf_q : l1_sf_q;
            load_query(query_begin, num_q_block_queries, dst_q, dst_sf);
            asc_sync_notify(PIPE_MTE2, PIPE_MTE1, event);
        }
    };
    if constexpr (!kFirst)
        set_flags<PIPE_MTE1, PIPE_MTE2, 2>();
    prefetch_query(0, 0);
    prefetch_data(0);
    for (uint64_t kv_split_idx = 0; kv_split_idx < num_kv_splits; ++kv_split_idx) {
        const auto kv_split = get_kv_split(kv_split_idx);
        for (uint32_t pair_idx = 0; pair_idx < 2; ++pair_idx) {
            const uint32_t query_mask = SplitKV::query_mask(kv_split->control, pair_idx);
            if (!query_mask)
                continue;
            const bool load_kv = pair_idx == 0 || !SplitKV::query_mask(kv_split->control, 0);
            const bool release_kv = pair_idx == 1 || !SplitKV::query_mask(kv_split->control, 1);
            const uint32_t issued_n = (SplitKV::num_blocks(kv_split->control) * kSparseBlockKV + 127) / 128 * 128;
            if (load_kv && (kv_split->control & SplitKV::kQBlockBegin)) {
                asc_sync_notify(PIPE_M, PIPE_MTE1, EVENT_ID2);
                asc_sync_wait(PIPE_M, PIPE_MTE1, EVENT_ID2);
                if constexpr (kFirst) {
                    asc_sync_notify(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
                    asc_sync_wait(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
                }
                const uint32_t query_begin = kv_split->query_begin, num_q_block_queries = SplitKV::num_q_block_queries(kv_split->control);
                if constexpr (kFirst) {
                    load_query(query_begin, num_q_block_queries, l1q, l1_sf_q);
                    asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
                    asc_sync_wait(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
                } else {
                    asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(query_stage));
                    prefetch_query(kv_split_idx + kv_split->num_q_block_kv_splits, query_stage ^ 1u);
                }
                const auto current_q = kFirst || query_stage == 0 ? l1q : next_l1q;
                const auto current_sf = kFirst || query_stage == 0 ? l1_sf_q : next_l1_sf_q;
                for (uint32_t idx = 0; idx < (num_q_block_queries + 1) / 2; ++idx) {
                    if (idx * 2 + 1 < num_q_block_queries) {
                        copy_l1_to_l0a(pair[idx], current_q, idx * 2 * kHeadPitch, 0);
                        copy_l1_to_l0a_mx(pair[idx], current_sf, idx * 2 * kHeadPitch, 0, kHeadDim);
                    }
                    for (uint32_t q_idx = 0; q_idx < min(2u, num_q_block_queries - idx * 2); ++q_idx) {
                        copy_l1_to_l0a(single[idx * 2 + q_idx], current_q, idx * 2 * kHeadPitch + q_idx * kHeadPitch, 0);
                        copy_l1_to_l0a_mx(single[idx * 2 + q_idx], current_sf, idx * 2 * kHeadPitch + q_idx * kHeadPitch, 0, kHeadDim);
                    }
                }
                if constexpr (!kFirst) {
                    asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(query_stage));
                    query_stage ^= 1u;
                }
                asc_sync_notify(PIPE_MTE1, PIPE_M, EVENT_ID2);
                asc_sync_wait(PIPE_MTE1, PIPE_M, EVENT_ID2);
            }
            const uint32_t current_b = l0b_stage_idx;
            const auto b_event = static_cast<event_t>(current_b);
            const auto rhs = l0b[current_b].as_mad_aligned(issued_n, kHeadDim);
            if (load_kv) {
                const auto input_event = static_cast<event_t>(2 + kv_stage_idx);
                if constexpr (kFirst) {
                    wait_intra_block(PIPE_MTE1, (kv_stage_idx ^ 1u) & 1u, kNumScoreStages + kv_stage_idx);
                } else {
                    asc_sync_wait(PIPE_MTE2, PIPE_MTE1, input_event);
                    prefetch_data(kv_split_idx + 1);
                }
                asc_sync_wait(PIPE_M, PIPE_MTE1, b_event);
                if constexpr (kFirst) {
                    copy_l1_to_l0b(rhs, l1kv[kv_stage_idx], 0, 0);
                    copy_l1_to_l0b_mx(rhs, l1_sf_kv[kv_stage_idx], 0, 0, kHeadDim);
                    set_intra_block(PIPE_MTE1, (kv_stage_idx ^ 1u) & 1u, kNumScoreStages + kv_stage_idx);
                } else {
                    const auto record = get_kv_split(kv_split_idx);
                    const uint32_t n = aligned(SplitKV::num_blocks(record->control) * kSparseBlockKV, kCompactPageTokens);
                    const auto data = l1kv.offset_bytes(kv_stage_idx * kKVStageBytes);
                    const l1_ptr<int16_t> sf(n, 2, data.addr + n * kDataBytes);
                    asc_copy_l12l0b(rhs.ptr(), data.ptr(), 0, 0, n / FRAC_MN,
                                    kHeadDim / get_frac_k<qk_dtype_t>(), n / FRAC_MN, issued_n / FRAC_MN);
                    copy_l1_to_l0b_mx(rhs.as_mad_aligned(n, kHeadDim), sf, 0, 0, kHeadDim);
                }
                asc_sync_notify(PIPE_MTE1, PIPE_M, b_event);
                asc_sync_wait(PIPE_MTE1, PIPE_M, b_event);
            }
            const uint32_t score_stage_idx = owner_stages[pair_idx]++ % kNumScoreStages;
            const uint32_t m = query_mask == 3 ? 2 * kHeadPitch : kHeadPitch;
            const auto result = l0c[l0c_stage_idx].as_mad_aligned(m, issued_n);
            const auto lhs = query_mask == 3 ? pair[pair_idx] : single[pair_idx * 2 + (query_mask == 2)];
            mad(result, lhs, rhs, m, issued_n, kHeadDim, asc_unit_flag_mode::ENABLE_UPDATE, true);
            if (release_kv)
                l0b_stage_idx = (l0b_stage_idx + 1) % kNumL0BStages;
            const uint32_t owner = pair_idx;
            wait_intra_block(PIPE_FIX, owner, score_stage_idx);
            copy_l0c_to_ub(ub_score[score_stage_idx].as_mad_aligned(m, issued_n), result, m, issued_n,
                           asc_dual_dst_mode::DUAL_DST_DISABLE, owner, asc_quant_mode::F322BF16,
                           true, false, asc_unit_flag_mode::ENABLE_UPDATE);
            set_intra_block(PIPE_FIX, owner, score_stage_idx);
            if (release_kv) {
                asc_sync_notify(PIPE_M, PIPE_MTE1, b_event);
                if constexpr (!kFirst)
                    asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(2 + kv_stage_idx));
                kv_stage_idx = (kv_stage_idx + 1) % kNumKVStages;
            }
            l0c_stage_idx ^= 1;
        }
    }
    // Drain all remaining pipe & intra-block tokens before persistent runtime returns.
    wait_flags<PIPE_M, PIPE_MTE1, kNumL0BStages>();
    if constexpr (!kFirst) {
        wait_flags<PIPE_MTE1, PIPE_MTE2, 2>();
        wait_flags<PIPE_MTE1, PIPE_MTE2, kNumKVStages, 2>();
    }
    for (uint32_t owner = 0; owner < 2; ++owner)
        for (uint32_t s = 0; s < kNumScoreStages; ++s)
            wait_intra_block(PIPE_FIX, owner, s);
    set_intra_block(PIPE_FIX, 0, kFinishFlag);
    set_intra_block(PIPE_FIX, 1, kFinishFlag);
#elif defined(__DAV_VEC__)
    const uint32_t aiv_idx = subblock_id;
    uint32_t owner_stage = 0, q_block_stage = 0;
    const auto get_num_owned_queries = [](uint32_t num_q_block_queries, uint32_t aiv_idx) __aicore__ {
        return num_q_block_queries > aiv_idx * 2 ? min(2u, num_q_block_queries - aiv_idx * 2) : 0;
    };
    const auto prefetch_kv = [&](uint64_t kv_split_idx, uint32_t chunk_begin = 0, uint32_t chunk_end = 2) __aicore__ {
        if constexpr (kFirst) {
            const uint32_t stage = kv_split_idx % kNumKVStages;
            if (kv_split_idx >= num_kv_splits || aiv_idx != ((stage ^ 1u) & 1u))
                return;
            const auto record = get_kv_split(kv_split_idx);
            paged_sparse_mqa_prefetch_kv_split<kSplitKV, kPageKV, kIsFP4, kSparseBlockKV>(
                inputs, raw_data, data_page_stride, raw_sf, sf_page_stride, physical_kv_token_starts,
                record->compact_page_idx, aligned(SplitKV::num_blocks(record->control) * kSparseBlockKV, kCompactPageTokens),
                ub_first_scratch.ptr(), chunk_begin, chunk_end);
        }
    };
    const auto publish_kv = [&](uint64_t kv_split_idx) __aicore__ {
        if constexpr (kFirst) {
            const uint32_t stage = kv_split_idx % kNumKVStages;
            if (kv_split_idx >= num_kv_splits || aiv_idx != ((stage ^ 1u) & 1u))
                return;
            const auto record = get_kv_split(kv_split_idx);
            const uint32_t n = aligned(SplitKV::num_blocks(record->control) * kSparseBlockKV, kCompactPageTokens);
            wait_intra_block(PIPE_MTE3, aiv_idx, kNumScoreStages + stage);
            paged_sparse_mqa_publish_kv_split<kSplitKV, kIsFP4>(
                compact, record->compact_page_idx, n,
                ub_first_scratch.ptr(), reinterpret_cast<__cbuf__ uint8_t*>(l1kv[stage].ptr()),
                reinterpret_cast<__cbuf__ uint8_t*>(l1_sf_kv[stage].ptr()));
            set_intra_block(PIPE_MTE3, aiv_idx, kNumScoreStages + stage);
        }
    };
    if constexpr (kFirst) {
        set_flags<PIPE_V, PIPE_MTE2, 2>();
        set_flags<PIPE_MTE3, PIPE_V, 2>();
        for (uint32_t idx = 0; idx < kNumKVStages; ++idx) {
            prefetch_kv(idx);
            publish_kv(idx);
        }
    }
    const auto prefetch_q_block = [&](uint64_t kv_split_idx, uint32_t stage) __aicore__ {
        if (kv_split_idx >= num_kv_splits)
            return;
        const auto event = static_cast<event_t>(2 + stage);
        asc_sync_wait(PIPE_V, PIPE_MTE2, event);
        auto dst_weights = stage ? next_weights.ptr() : ub_weights.ptr();
        auto dst_mapping = stage ? next_ub_mapping.ptr() : ub_mapping.ptr();
        const auto kv_split = get_kv_split(kv_split_idx);
        const uint32_t query_begin = kv_split->query_begin, num_q_block_queries = SplitKV::num_q_block_queries(kv_split->control);
        const uint32_t num_owned_queries = get_num_owned_queries(num_q_block_queries, aiv_idx);
        if (num_owned_queries) {
            copy_gm_to_ub(dst_weights, weights + static_cast<uint64_t>(query_begin + aiv_idx * 2) * weights_stride,
                          weights_stride == kNumHeads ? 1 : num_owned_queries, weights_stride == kNumHeads ? num_owned_queries * kNumHeads : kNumHeads,
                          static_cast<uint64_t>(weights_stride == kNumHeads ? num_owned_queries * kNumHeads : weights_stride) * sizeof(bfloat16_t));
            copy_gm_to_ub(dst_mapping, mapping + static_cast<uint64_t>(query_begin + aiv_idx * 2) * (kMaxOutputTokens / kSparseBlockKV),
                          1, num_owned_queries * (kMaxOutputTokens / kSparseBlockKV), num_owned_queries * (kMaxOutputTokens / kSparseBlockKV) * sizeof(uint16_t),
                          asc_load_l2_cache_mode::NOTALLOC_KEEP);
        }
        asc_sync_notify(PIPE_MTE2, PIPE_V, event);
    };
    set_flags<PIPE_V, PIPE_MTE2, 2, 2>();
    prefetch_q_block(0, 0);
    asc_sync_notify(PIPE_MTE3, PIPE_V, EVENT_ID2);
    uint32_t output_begins[2] = {};
    set_intra_blocks<PIPE_V, kNumScoreStages>(aiv_idx);
    for (uint64_t kv_split_idx = 0; kv_split_idx < num_kv_splits; ++kv_split_idx) {
        const auto kv_split = get_kv_split(kv_split_idx);
        for (uint32_t pair_idx = 0; pair_idx < 2; ++pair_idx) {
            const uint32_t query_mask = SplitKV::query_mask(kv_split->control, pair_idx);
            if (!query_mask)
                continue;
            const bool load_kv = pair_idx == 0 || !SplitKV::query_mask(kv_split->control, 0);
            const bool release_kv = pair_idx == 1 || !SplitKV::query_mask(kv_split->control, 1);
            if (load_kv && (kv_split->control & SplitKV::kQBlockBegin)) {
                asc_sync_wait(PIPE_MTE3, PIPE_V, EVENT_ID2);
                output_begins[0] = kv_split->output_ranges[aiv_idx * 2] & 65535u;
                output_begins[1] = kv_split->output_ranges[aiv_idx * 2 + 1] & 65535u;
                asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(2 + q_block_stage));
                vf_scale_reindex_weights(q_block_stage == 0 ? ub_weights.ptr() : next_weights.ptr());
                prefetch_q_block(kv_split_idx + kv_split->num_q_block_kv_splits, q_block_stage ^ 1u);
            }
            if (load_kv)
                prefetch_kv(kv_split_idx + kNumKVStages, 0, 1);
            if (aiv_idx == pair_idx) {
                const uint32_t issued_n = (SplitKV::num_blocks(kv_split->control) * kSparseBlockKV + 127) / 128 * 128;
                const uint32_t score_stage_idx = owner_stage++ % kNumScoreStages;
                wait_intra_block(PIPE_V, aiv_idx, score_stage_idx);
                const auto reduce = [&](auto num_elems) __aicore__ {
                    auto current_weights = q_block_stage == 0 ? ub_weights.ptr() : next_weights.ptr();
                    auto current_mapping = q_block_stage == 0 ? ub_mapping.ptr() : next_ub_mapping.ptr();
                    constexpr uint32_t kNumElems = decltype(num_elems)::value;
                    const uint32_t num_blocks = SplitKV::num_blocks(kv_split->control);
                    const auto control = reinterpret_cast<__gm__ volatile uint32_t*>(&kv_split->control);
                    const uint32_t num_blocks1 = (*control >> SplitKV::kNumBlocksShift) & 127u;
                    const uint32_t begin0 = (kv_split->map_begins[pair_idx] & 65535u);
                    const uint32_t begin1 = (kv_split->map_begins[pair_idx] >> 16);
                    if (query_mask == 3)
                        vf_sparse_mqa_logits_reduce_scatter<kSparseBlockKV, kNumElems, kNumHeads, 2>(
                            ub_score[score_stage_idx].ptr(), current_weights, ub_q_block_logits.ptr(), current_mapping, begin0, begin1, num_blocks, num_blocks1, output_begins[0], output_begins[1]);
                    else
                        vf_sparse_mqa_logits_reduce_scatter<kSparseBlockKV, kNumElems, kNumHeads, 1>(
                            ub_score[score_stage_idx].ptr(), current_weights + (query_mask == 2 ? kNumHeads : 0),
                            ub_q_block_logits.ptr() + (query_mask == 2 ? kMaxOutputTokens : 0),
                            current_mapping, begin0, begin1, num_blocks, num_blocks1, output_begins[query_mask == 2], 0);
                };
                switch (issued_n) {
                    case 128: reduce(std::integral_constant<uint32_t, 128>{}); break;
                    case 256: reduce(std::integral_constant<uint32_t, 256>{}); break;
                    case 384: reduce(std::integral_constant<uint32_t, 384>{}); break;
                    case 512: reduce(std::integral_constant<uint32_t, 512>{}); break;
                }
                set_intra_block(PIPE_V, aiv_idx, score_stage_idx);
            }
            if (load_kv)
                prefetch_kv(kv_split_idx + kNumKVStages, 1, 2);
            if (release_kv)
                publish_kv(kv_split_idx + kNumKVStages);
            if (release_kv && (kv_split->control & SplitKV::kQBlockEnd)) {
                asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(2 + q_block_stage));
                q_block_stage ^= 1u;
                const uint32_t query_begin = kv_split->query_begin, num_q_block_queries = SplitKV::num_q_block_queries(kv_split->control);
                const uint32_t num_owned_queries = get_num_owned_queries(num_q_block_queries, aiv_idx);
                asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID2);
                asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID2);
                for (uint32_t local_query_idx = 0; local_query_idx < num_owned_queries; ++local_query_idx) {
                    const uint32_t q_idx = aiv_idx * 2 + local_query_idx, range = kv_split->output_ranges[q_idx];
                    const uint32_t begin = output_begins[local_query_idx], count = (range & 65535u) + (range >> 16) - begin;
                    if (count)
                        copy_ub_to_gm(logits + static_cast<uint64_t>(query_begin + q_idx) * logits_stride + begin,
                                      ub_q_block_logits.ptr() + local_query_idx * kMaxOutputTokens, 1, count, count * sizeof(bfloat16_t), asc_store_l2_cache_mode::NOTALLOC_CLEAN);
                }
                asc_sync_notify(PIPE_MTE3, PIPE_V, EVENT_ID2);
            }
        }
    }
    asc_sync_wait(PIPE_MTE3, PIPE_V, EVENT_ID2);
    wait_flags<PIPE_V, PIPE_MTE2, 2, 2>();
    if constexpr (kFirst) {
        wait_flags<PIPE_V, PIPE_MTE2, 2>();
        wait_flags<PIPE_MTE3, PIPE_V, 2>();
        for (uint32_t s = 0; s < kNumKVStages; ++s)
            if (aiv_idx == ((s ^ 1u) & 1u))
                wait_intra_block(PIPE_MTE3, aiv_idx, kNumScoreStages + s);
    }
    wait_intra_block(PIPE_MTE3, aiv_idx, kFinishFlag);
#endif
}

template <bool kFirst>
static __aicore__ __attribute__((noinline)) void run_reindex_score(__gm__ int64_t* args) {
    if (args[12] <= 0)
        return;
    auto key = reinterpret_cast<__gm__ Tensor*>(args[3]);
    auto scale = reinterpret_cast<__gm__ Tensor*>(args[4]);
    auto weights_t = reinterpret_cast<__gm__ Tensor*>(args[2]);
    auto logits_t = reinterpret_cast<__gm__ Tensor*>(args[11]);
    const uint32_t worker = get_block_idx(args);
    const uint32_t workers = get_block_num(args);
    uint32_t subblock_id = 0;
#if defined(__DAV_VEC__)
    subblock_id = get_sub_block_id(args);
#endif
    const auto sync_intra_core = []() __aicore__ {
        asc_sync_pipe(PIPE_ALL);
#if defined(__DAV_CUBE__)
        asc_sync_intra_arrive(PIPE_FIX, 8);
        asc_sync_intra_arrive(PIPE_FIX, 24);
        asc_sync_intra_wait(PIPE_FIX, 9);
        asc_sync_intra_wait(PIPE_FIX, 25);
        asc_sync_notify(PIPE_FIX, PIPE_MTE2, EVENT_ID7);
        asc_sync_wait(PIPE_FIX, PIPE_MTE2, EVENT_ID7);
#elif defined(__DAV_VEC__)
        asc_sync_intra_wait(PIPE_V, 8);
        asc_sync_intra_arrive(PIPE_V, 9);
        asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID7);
        asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID7);
#endif
    };
    sync_intra_core();
    const uint64_t saved_ctrl = get_ctrl();
    asc_init();
    const uint32_t weights_stride = static_cast<uint32_t>(weights_t->strides[0]);
    const uint32_t logits_stride = static_cast<uint32_t>(logits_t->strides[0]);
    const uint64_t data_page_stride = static_cast<uint64_t>(key->strides[0]);
    const uint64_t sf_page_stride = static_cast<uint64_t>(scale->strides[0]);
    for (uint32_t core_id = worker; core_id < kNumAICores; core_id += workers) {
        if (core_id != worker)
            sync_intra_core();
        if (key->shapes[1] == 64) {
            paged_sparse_mqa_logits_core<kFirst, true, 32, 8, 64>(
                core_id, subblock_id, weights_stride, logits_stride,
                data<uint8_t>(args, 0), reinterpret_cast<__gm__ int16_t*>(data<uint8_t>(args, 1)),
                SparseInput<64>{data<uint32_t>(args, 9), reinterpret_cast<uintptr_t>(data<uint8_t>(args, 8)),
                    static_cast<uint64_t>(reinterpret_cast<__gm__ Tensor*>(args[8])->strides[0])},
                data<uint8_t>(args, 3), data_page_stride,
                data<uint8_t>(args, 4), sf_page_stride,
                data<uint8_t>(args, 10), data<bfloat16_t>(args, 2), data<bfloat16_t>(args, 11),
                data<uint32_t>(args, 5), reinterpret_cast<__gm__ uint16_t*>(data<int16_t>(args, 6)),
                data<uint32_t>(args, 7));
        } else {
            paged_sparse_mqa_logits_core<kFirst, true, 32, 8, 128>(
                core_id, subblock_id, weights_stride, logits_stride,
                data<uint8_t>(args, 0), reinterpret_cast<__gm__ int16_t*>(data<uint8_t>(args, 1)),
                SparseInput<128>{data<uint32_t>(args, 9), reinterpret_cast<uintptr_t>(data<uint8_t>(args, 8)),
                    static_cast<uint64_t>(reinterpret_cast<__gm__ Tensor*>(args[8])->strides[0])},
                data<uint8_t>(args, 3), data_page_stride,
                data<uint8_t>(args, 4), sf_page_stride,
                data<uint8_t>(args, 10), data<bfloat16_t>(args, 2), data<bfloat16_t>(args, 11),
                data<uint32_t>(args, 5), reinterpret_cast<__gm__ uint16_t*>(data<int16_t>(args, 6)),
                data<uint32_t>(args, 7));
        }
    }
    asc_sync();
    set_ctrl(saved_ctrl);
}

}  // namespace deep_gemm


#endif
extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
    deep_gemm::run_reindex_score<true>(args);
}
