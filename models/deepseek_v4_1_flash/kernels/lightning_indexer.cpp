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

// AICore's text-only loader rejects allocated .rodata sections; disable
// device-side assert strings from asc_assert.h when compiling for AICore.
#if defined(__CCE_AICORE__) && !defined(NDEBUG)
#define NDEBUG
#endif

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
    if constexpr (kPageSize == 64 || kPageSize == 128) {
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
                // Each FP32 vector holds one C2A page or half a C1A page.
                constexpr uint32_t vectors_per_page = kPageSize / lanes;
                const uint32_t page = p / vectors_per_page;
                const uint32_t reverse = (reversed_pairs >> (page / 2)) & 1u;
                const uint32_t offset = (page ^ reverse) * kPageSize + (p % vectors_per_page) * lanes;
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
        default: ascendc_assert(false, "Unsupported issued_n for MQA logits reduction");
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
    __gm__ uint8_t* raw_data, uint64_t data_page_stride,
    __gm__ uint8_t* raw_sf, uint64_t sf_page_stride,
    __gm__ uint32_t* physical_kv_token_starts, uint32_t page, uint32_t num_rows,
    __ubuf__ uint8_t* scratch, uint32_t chunk_begin, uint32_t chunk_end
) {
    constexpr uint32_t kDataBytes = kHeadDim / (kIsFP4 ? 2 : 1);
    constexpr uint32_t kRows = kSplitKV / 2, kTokenBytes = kDataBytes + kSparseSFBytes, kRawBytes = kRows * kTokenBytes;
    constexpr uint32_t kStageBytes = 2 * kRawBytes;
    static_assert(kPageKV == 64 || kPageKV == 128);
    const auto byte_offset = [](uint32_t token, uint64_t page_stride, uint32_t token_bytes) __aicore__ {
        return static_cast<uint64_t>(token / kPageKV) * page_stride + (token % kPageKV) * token_bytes;
    };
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
            const auto copy_region = [&](uint32_t token_bytes, uint64_t page_stride, __gm__ uint8_t* src, __ubuf__ uint8_t* dst) __aicore__ {
                const uint32_t block_bytes = kSparseBlockKV * token_bytes;
                dst += block_idx * block_bytes;
                const uint64_t off0 = byte_offset(first, page_stride, token_bytes);
                if (second != 0xffffffffu && second != first) {
                    const uint64_t off1 = byte_offset(second, page_stride, token_bytes);
                    if (off1 > off0 && (off1 - off0) <= (1ull << 40) - 1) {
                        copy_gm_to_ub(dst, src + off0, 2, block_bytes, off1 - off0, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
                        return;
                    }
                }
                copy_gm_to_ub(dst, src + off0, 1, block_bytes, block_bytes, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
                if (second != 0xffffffffu) {
                    const uint64_t off1 = byte_offset(second, page_stride, token_bytes);
                    copy_gm_to_ub(dst + block_bytes, src + off1, 1, block_bytes, block_bytes, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
                }
            };
            copy_region(kDataBytes, data_page_stride, raw_data, raw);
            copy_region(kSparseSFBytes, sf_page_stride, raw_sf, raw + kRows * kDataBytes);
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
    __gm__ uint8_t* raw_data, uint64_t data_page_stride,
    __gm__ uint8_t* raw_sf, uint64_t sf_page_stride,
    __gm__ uint8_t* compact, __gm__ bfloat16_t* weights, __gm__ bfloat16_t* logits,
    __gm__ uint32_t* physical_kv_token_starts, __gm__ uint16_t* mapping, __gm__ uint32_t* kv_splits, uint32_t split_capacity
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

    // Each producer publishes the begin and end of its half as one word.
    // Observe the pair together before deriving an address from either field.
    auto ranges = reinterpret_cast<__gm__ uint64_t*>(kv_splits) + 2 * core_id;
    const uint64_t first = asc_load_dev(ranges);
    const uint64_t second = asc_load_dev(ranges + 1);
    const uint32_t first_begin = first, first_end = first >> 32;
    const uint32_t second_begin = second, second_end = second >> 32;
    if (first_begin > first_end || first_end > split_capacity ||
        second_begin > second_end || second_end > split_capacity)
        trap();
    const uint32_t num_first_kv_splits = first_end - first_begin;
    const uint64_t num_kv_splits = num_first_kv_splits + static_cast<uint64_t>(second_end - second_begin);
    const auto kv_split_records = reinterpret_cast<__gm__ SplitKV*>(kv_splits + 4 * kNumAICores);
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
                raw_data, data_page_stride, raw_sf, sf_page_stride, physical_kv_token_starts,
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
    if (args[10] <= 0)
        return;
    auto key = reinterpret_cast<__gm__ Tensor*>(args[3]);
    auto scale = reinterpret_cast<__gm__ Tensor*>(args[4]);
    auto weights_t = reinterpret_cast<__gm__ Tensor*>(args[2]);
    auto logits_t = reinterpret_cast<__gm__ Tensor*>(args[9]);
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
    // The plan is produced by other vector cores. Its scalar descriptors
    // may occupy addresses used by a preceding step.
    asc_dcci_entire_out();
    asc_sync_data_barrier(DSB_DDR);
    // Two range pairs per cluster precede the split records.
    constexpr uint32_t header_words = 4 * kNumAICores;
    const auto split_tensor = reinterpret_cast<__gm__ Tensor*>(args[7]);
    const uint32_t split_words = static_cast<uint32_t>(split_tensor->shapes[0]);
    if (split_words < header_words)
        trap();
    const uint32_t split_capacity = (split_words - header_words) / kSplitKVWords;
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
                data<uint8_t>(args, 3), data_page_stride,
                data<uint8_t>(args, 4), sf_page_stride,
                data<uint8_t>(args, 8), data<bfloat16_t>(args, 2), data<bfloat16_t>(args, 9),
                data<uint32_t>(args, 5), reinterpret_cast<__gm__ uint16_t*>(data<int16_t>(args, 6)),
                data<uint32_t>(args, 7), split_capacity);
        } else {
            paged_sparse_mqa_logits_core<kFirst, true, 32, 8, 128>(
                core_id, subblock_id, weights_stride, logits_stride,
                data<uint8_t>(args, 0), reinterpret_cast<__gm__ int16_t*>(data<uint8_t>(args, 1)),
                data<uint8_t>(args, 3), data_page_stride,
                data<uint8_t>(args, 4), sf_page_stride,
                data<uint8_t>(args, 8), data<bfloat16_t>(args, 2), data<bfloat16_t>(args, 9),
                data<uint32_t>(args, 5), reinterpret_cast<__gm__ uint16_t*>(data<int16_t>(args, 6)),
                data<uint32_t>(args, 7), split_capacity);
        }
    }
    asc_sync();
    set_ctrl(saved_ctrl);
}

}  // namespace deep_gemm

#if defined(__DAV_VEC__)
// Pure-AIV Ascend A5 SIMD kernel for DeepSeek V4.1 Flash projected index query:
// slices the appended BF16 Q_B columns from projected_query, applies interleaved tail-64
// RoPE, and quantizes to group-32 UE8M0 MXFP4 (round-half-away-from-zero).
namespace index_q_rope {
using namespace __cce_simd;

__aicore__ inline __gm__ Tensor* tensor_desc(__gm__ int64_t* args, int slot) {
    return reinterpret_cast<__gm__ Tensor*>(args[slot]);
}

// Convert 128 normalized FP32 values (64 even + 64 odd lanes) into 64 packed
// FP4 E2M1x2 bytes using hardware ::vcvt with exact round-half-away-from-zero.
__simd_callee__ inline void vf_quant_128_to_fp4_away_zero(
    __ubuf__ uint8_t* dst_fp4, vector_float e_scaled, vector_float o_scaled,
    vector_bool full32, vector_bool full16, vector_bool full8
) {
    vector_float f0, f1;
    asc_intlv(f0, f1, e_scaled, o_scaled);

    vector_uint16_t lo16, hi16;
    asc_deintlv(lo16, hi16, reinterpret_cast<vector_uint16_t&>(f0), reinterpret_cast<vector_uint16_t&>(f1));

    vector_uint16_t abs_mask, sign_mask;
    asc_duplicate_scalar(abs_mask, static_cast<uint16_t>(0x7fffu), full16);
    asc_duplicate_scalar(sign_mask, static_cast<uint16_t>(0x8000u), full16);

    vector_uint16_t abs_hi, mag, sign_hi, high, sticky_u16;
    asc_and(abs_hi, hi16, abs_mask, full16);
    asc_and(sign_hi, hi16, sign_mask, full16);

    // Clamp magnitude to 6.0f (BF16 0x40c0 = 16576); map NaN -> 0.
    vector_bool is_nan_hi, is_nan_lo, is_nan, lo_nz;
    asc_gt_scalar(is_nan_hi, abs_hi, static_cast<uint16_t>(0x7f80u), full16);
    asc_eq_scalar(is_nan_lo, abs_hi, static_cast<uint16_t>(0x7f80u), full16);
    asc_ne_scalar(lo_nz, lo16, static_cast<uint16_t>(0u), full16);
    asc_and(is_nan_lo, is_nan_lo, lo_nz, full16);
    asc_or(is_nan, is_nan_hi, is_nan_lo, full16);

    asc_min_scalar(mag, abs_hi, static_cast<uint16_t>(16576u), full16);

    // Setting BF16 bit 0 pushes all exact midpoints (whose low 5 mantissa bits are 0)
    // above midpoint while keeping non-midpoints on the same side -> exact
    // round-half-away-from-zero via ROUND_R.
    vector_uint16_t one_u16, zero_u16;
    asc_duplicate_scalar(one_u16, static_cast<uint16_t>(1u), full16);
    asc_duplicate_scalar(zero_u16, static_cast<uint16_t>(0u), full16);
    asc_or(high, mag, sign_hi, full16);
    asc_or(sticky_u16, high, one_u16, full16);
    asc_select(sticky_u16, zero_u16, sticky_u16, is_nan);

    vector_f4e2m1x2 fp4_vec;
    ::vcvt(fp4_vec, reinterpret_cast<vector_bfloat16_t&>(sticky_u16), full8, ROUND_R, PART_P0, MODE_ZEROING);
    asc_storealign_pack_quarter(reinterpret_cast<__ubuf__ uint32_t*>(dst_fp4),
                                reinterpret_cast<vector_uint32_t&>(fp4_vec), full32);
}

// Quantize one 128-element row (even[0..63], odd[0..63]) to group-32 UE8M0 FP4
// and return 4 UE8M0 scale codes in lanes 0..3 of a vector_uint32_t.
__simd_callee__ inline vector_uint32_t vf_quant_row128_ue8m0(
    __ubuf__ uint8_t* dst_fp4, vector_float even, vector_float odd,
    vector_uint32_t pair_lo, vector_uint32_t pair_hi, vector_uint32_t group_idx32,
    vector_bool full32, vector_bool full16, vector_bool full8
) {
    vector_float ae, ao, mpair, max16;
    asc_abs(ae, even, full32);
    asc_abs(ao, odd, full32);
    asc_max(mpair, ae, ao, full32);
    asc_reduce_max_datablock(max16, mpair, full32);

    vector_uint32_t m0_bits, m1_bits;
    asc_gather(m0_bits, reinterpret_cast<vector_uint32_t&>(max16), pair_lo);
    asc_gather(m1_bits, reinterpret_cast<vector_uint32_t&>(max16), pair_hi);

    vector_float amax32, clamped, raw_scale;
    asc_max(amax32, reinterpret_cast<vector_float&>(m0_bits), reinterpret_cast<vector_float&>(m1_bits), full32);
    asc_max_scalar(clamped, amax32, 0x1.8p-124f, full32);              // 6 * 2^-126
    asc_mul_scalar(raw_scale, clamped, 0x1.5555555555555p-3f, full32); // * (1/6)

    // exp = ceil(log2(raw_scale)) + 127 = (bits + 0x007fffff) >> 23, clamped to <= 254.
    vector_uint32_t bits_plus, exp_u32, inv_exp_base, inv_exp, inv_bits, inv_g_bits;
    asc_add_scalar(bits_plus, reinterpret_cast<vector_uint32_t&>(raw_scale), 0x007fffffu, full32);
    asc_shiftright_scalar(exp_u32, bits_plus, static_cast<uint32_t>(23u), full32);
    asc_min_scalar(exp_u32, exp_u32, 254u, full32);

    asc_duplicate_scalar(inv_exp_base, 254u, full32);
    asc_sub(inv_exp, inv_exp_base, exp_u32, full32);
    vector_bool exp_ok;
    asc_le_scalar(exp_ok, exp_u32, 254u, full32);
    vector_uint32_t zero_u32;
    asc_duplicate_scalar(zero_u32, 0u, full32);
    asc_select(inv_exp, inv_exp, zero_u32, exp_ok);
    asc_shiftleft_scalar(inv_bits, inv_exp, static_cast<uint32_t>(23u), full32);

    asc_gather(inv_g_bits, inv_bits, group_idx32);
    vector_float inv_g = reinterpret_cast<vector_float&>(inv_g_bits);

    vector_float e_scaled, o_scaled;
    asc_mul(e_scaled, even, inv_g, full32);
    asc_mul(o_scaled, odd, inv_g, full32);

    vf_quant_128_to_fp4_away_zero(dst_fp4, e_scaled, o_scaled, full32, full16, full8);
    return exp_u32;
}

// Non-FMA interleaved RoPE applied in-place on 64 even + 64 odd lanes where
// cos_vec = [1..1, cos[0..31]], sin_vec = [0..0, sin[0..31]].
__simd_callee__ inline void vf_interleaved_rope_tail64(
    vector_float& even, vector_float& odd, vector_float cos_vec, vector_float sin_vec, vector_bool full32
) {
    vector_float ec, os, es, oc, re, im;
    asc_mul(ec, even, cos_vec, full32);
    asc_mul(os, odd, sin_vec, full32);
    asc_mul(es, even, sin_vec, full32);
    asc_mul(oc, odd, cos_vec, full32);
    asc_sub(re, ec, os, full32);
    asc_add(im, es, oc, full32);
    even = re;
    odd = im;
}

__simd_vf__ inline void vf_init_cossin_prefix(__ubuf__ float* ub_cos, __ubuf__ float* ub_sin) {
    vector_bool full32 = asc_create_mask_b32(PAT_ALL);
    vector_float ones, zeros;
    asc_duplicate_scalar(ones, 1.0f, full32);
    asc_duplicate_scalar(zeros, 0.0f, full32);
    asc_storealign(ub_cos, ones, full32);
    asc_storealign(ub_sin, zeros, full32);
}

__simd_vf__ inline void vf_index_q_rope_fp4_16heads(
    __ubuf__ bfloat16_t* ub_x, __ubuf__ float* ub_cos, __ubuf__ float* ub_sin,
    __ubuf__ uint8_t* ub_out, __ubuf__ uint8_t* ub_sf
) {
    vector_bool full32 = asc_create_mask_b32(PAT_ALL);
    vector_bool full16 = asc_create_mask_b16(PAT_ALL);
    vector_bool full8 = asc_create_mask_b8(PAT_ALL);

    vector_float cos_vec, sin_vec;
    asc_loadalign(cos_vec, ub_cos);
    asc_loadalign(sin_vec, ub_sin);

    vector_int32_t lane_s32;
    asc_arange(lane_s32, 0);
    vector_uint32_t lane = reinterpret_cast<vector_uint32_t&>(lane_s32);

    vector_uint32_t mask3, lane_mod4, pair_lo, pair_hi, group_idx32, lane_div4;
    asc_duplicate_scalar(mask3, 3u, full32);
    asc_and(lane_mod4, lane, mask3, full32);
    asc_shiftleft_scalar(pair_lo, lane_mod4, 1u, full32);
    asc_add_scalar(pair_hi, pair_lo, 1u, full32);
    asc_shiftright_scalar(group_idx32, lane, 4u, full32);
    asc_shiftright_scalar(lane_div4, lane, 2u, full32);

    vector_uint32_t sf_acc;
    asc_duplicate_scalar(sf_acc, 0u, full32);

    #pragma unroll 4
    for (uint32_t h = 0; h < 16u; ++h) {
        vector_bfloat16_t x_bf;
        asc_loadalign(x_bf, ub_x + h * 128u);

        vector_float even, odd;
        ::vcvt(even, x_bf, full16, PART_EVEN, MODE_ZEROING);
        ::vcvt(odd, x_bf, full16, PART_ODD, MODE_ZEROING);

        vf_interleaved_rope_tail64(even, odd, cos_vec, sin_vec, full32);

        vector_uint32_t exp_u32 = vf_quant_row128_ue8m0(
            ub_out + h * 64u, even, odd, pair_lo, pair_hi, group_idx32, full32, full16, full8);

        // Gather exp_u32[lane & 3] into lanes [h*4 .. h*4+3] of sf_acc (64 uint32 -> 64 scale bytes).
        vector_uint32_t exp_rep;
        asc_gather(exp_rep, exp_u32, lane_mod4);
        vector_bool h_mask;
        asc_eq_scalar(h_mask, lane_div4, h, full32);
        asc_select(sf_acc, exp_rep, sf_acc, h_mask);
    }

    asc_storealign_pack_quarter(reinterpret_cast<__ubuf__ uint32_t*>(ub_sf), sf_acc, full32);
}

static __aicore__ __attribute__((noinline)) void run_index_q_rope_fp4(__gm__ int64_t* args) {
    auto* proj_t = tensor_desc(args, 0);
    auto* cos_t = tensor_desc(args, 1);
    auto* sin_t = tensor_desc(args, 2);
    auto* out_t = tensor_desc(args, 3);
    auto* sf_t = tensor_desc(args, 4);

    auto* proj = data<bfloat16_t>(args, 0);
    auto* cosine = data<float>(args, 1);
    auto* sine = data<float>(args, 2);
    auto* out = data<uint8_t>(args, 3);
    auto* out_sf = data<uint8_t>(args, 4);

    const int32_t num_tokens = static_cast<int32_t>(args[6]);
    const int64_t col_offset = args[7];
    if (num_tokens <= 0) return;
    asc_sync_pipe(PIPE_ALL);
    const uint64_t saved_ctrl = get_ctrl();
    asc_init();

    const int32_t worker = get_block_idx(args);
    const int32_t workers = get_block_num(args);
    const int64_t proj_stride = proj_t->strides[0];
    const int64_t cos_stride = cos_t->strides[0];
    const int64_t sin_stride = sin_t->strides[0];
    const int64_t out_stride = out_t->strides[0];
    const int64_t sf_stride = sf_t->strides[0];

    // 2-stage UB layout (11.5 KiB total).
    constexpr uint32_t kStages = 2;
    constexpr uint32_t kXBytes = 16 * 128 * 2;    // 4096 B
    constexpr uint32_t kCosBytes = 64 * 4;        // 256 B (first 32 = 1.0, next 32 = cos)
    constexpr uint32_t kSinBytes = 64 * 4;        // 256 B (first 32 = 0.0, next 32 = sin)
    constexpr uint32_t kOutBytes = 16 * 64;       // 1024 B
    constexpr uint32_t kSfBytes = 64;             // 64 B (pad to 256 B)
    constexpr uint32_t kStageStride = kXBytes + kCosBytes + kSinBytes + kOutBytes + 256u;

    auto* ub_base = reinterpret_cast<__ubuf__ uint8_t*>(0);
    for (uint32_t s = 0; s < kStages; ++s) {
        auto* st = ub_base + s * kStageStride;
        vf_init_cossin_prefix(reinterpret_cast<__ubuf__ float*>(st + kXBytes),
                              reinterpret_cast<__ubuf__ float*>(st + kXBytes + kCosBytes));
    }
    asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID0);
    asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID1);
    asc_sync_notify(PIPE_MTE3, PIPE_V, EVENT_ID0);
    asc_sync_notify(PIPE_MTE3, PIPE_V, EVENT_ID1);

    const int32_t total_tasks = num_tokens * 2;
    uint32_t stage = 0;
    for (int32_t task = worker; task < total_tasks; task += workers) {
        const int64_t t = task >> 1;
        const int64_t half = task & 1;
        auto* st = ub_base + stage * kStageStride;
        auto* ub_x = reinterpret_cast<__ubuf__ bfloat16_t*>(st);
        auto* ub_cos = reinterpret_cast<__ubuf__ float*>(st + kXBytes);
        auto* ub_sin = reinterpret_cast<__ubuf__ float*>(st + kXBytes + kCosBytes);
        auto* ub_out = st + kXBytes + kCosBytes + kSinBytes;
        auto* ub_sf = ub_out + kOutBytes;

        const auto ev = static_cast<event_t>(stage);
        asc_sync_wait(PIPE_V, PIPE_MTE2, ev);
        asc_copy_gm2ub_align(ub_x, proj + t * proj_stride + col_offset + half * 2048,
                             1, kXBytes, 0, 0, false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
                             kXBytes, kXBytes);
        asc_copy_gm2ub_align(ub_cos + 32, cosine + t * cos_stride,
                             1, 128, 0, 0, false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, 128, 128);
        asc_copy_gm2ub_align(ub_sin + 32, sine + t * sin_stride,
                             1, 128, 0, 0, false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, 128, 128);
        asc_sync_notify(PIPE_MTE2, PIPE_V, ev);

        asc_sync_wait(PIPE_MTE2, PIPE_V, ev);
        asc_sync_wait(PIPE_MTE3, PIPE_V, ev);
        vf_index_q_rope_fp4_16heads(ub_x, ub_cos, ub_sin, ub_out, ub_sf);
        asc_sync_notify(PIPE_V, PIPE_MTE2, ev);
        asc_sync_notify(PIPE_V, PIPE_MTE3, ev);

        asc_sync_wait(PIPE_V, PIPE_MTE3, ev);
        asc_copy_ub2gm_align(out + t * out_stride + half * 1024, ub_out,
                             1, kOutBytes, asc_store_l2_cache_mode::NOTALLOC_CLEAN, kOutBytes, kOutBytes);
        asc_copy_ub2gm_align(out_sf + t * sf_stride + half * 64, ub_sf,
                             1, kSfBytes, asc_store_l2_cache_mode::NOTALLOC_CLEAN, kSfBytes, kSfBytes);
        asc_sync_notify(PIPE_MTE3, PIPE_V, ev);
        stage ^= 1u;
    }

    asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID1);
    asc_sync_wait(PIPE_MTE3, PIPE_V, EVENT_ID0);
    asc_sync_wait(PIPE_MTE3, PIPE_V, EVENT_ID1);
    asc_sync_pipe(PIPE_ALL);
    asc_sync();
    set_ctrl(saved_ctrl);
}
}  // namespace index_q_rope
#endif  // __DAV_VEC__
#endif  // !PREFILL_FP32_HEAD_SUM

#if defined(__DAV_VEC__)
#include <c_api/asc_simd.h>

// DeepSelect: Ascend configuration and row selection.
#include <cstdint>
#include <type_traits>

#include <kernel_operator.h>

namespace topk_select_ascend {

inline constexpr uint32_t MAX_VOCAB_SIZE = 2 * 1024 * 1024;

// ---------------------------------------------------------------------------
// Compile-time constants
// ---------------------------------------------------------------------------

inline constexpr uint32_t TOPK_COMPACT_PADDING = 256;
inline constexpr uint32_t TOPK_HISTOGRAM_BINS = 256;
inline constexpr uint32_t TOPK_UB_LIMIT_BYTES = 248 * 1024;
inline constexpr uint32_t VST_VLD_ALIGN_BYTES = 32;
inline constexpr uint32_t VST_VLD_ALIGN_ELEMENTS = VST_VLD_ALIGN_BYTES / sizeof(uint16_t);

template <typename T1, typename T2>
__aicore__ constexpr auto ceil_div(T1 a, T2 b) -> decltype(a + b) {
    return (a + b - 1) / b;
}

template <typename T1, typename T2>
__aicore__ constexpr auto aligned(T1 a, T2 b) -> decltype(a + b) {
    return ceil_div(a, b) * b;
}

struct TopkPage {
    uint32_t start_offset;
    uint32_t len;
};

// Map each logical scan page to a physical input range. Short inputs are scanned sequentially.
// For longer inputs, full pages are visited in a randomized order, while the physical tail is
// split at a 128-element boundary. The last tail segment is placed at the end of warmup, and the
// preceding segment is visited last, keeping page starts aligned and avoiding out-of-bounds loads.
template <uint32_t kWarmupPages, uint32_t kShufflePageSize>
struct TopkPermGenerator {
    uint32_t valid_len;
    uint32_t num_pages;
    uint32_t size;
    uint32_t seed0;
    uint32_t seed1;

    __aicore__ TopkPermGenerator(uint32_t valid_len, uint64_t seed)
        : valid_len(valid_len),
          num_pages(ceil_div(valid_len, kShufflePageSize)),
          size(num_pages > 1 ? num_pages - 2 : 0),
          seed0(static_cast<uint16_t>(seed)),
          seed1(static_cast<uint16_t>(seed >> 16) % (size == 0 ? 1 : size)) {}

    __aicore__ inline uint32_t reflect(uint32_t value, uint32_t pivot, uint32_t size) const {
        return value <= pivot ? pivot - value : size + pivot - value;
    }

    __aicore__ inline TopkPage get_page_id(uint32_t logical_page_id) const {
#if defined(PREFILL_FP32_HEAD_SUM)
        // Prefill resolves equal scores by the earliest logical key. Preserve
        // that order across both the warmup and subsequent candidate blocks.
        const uint32_t start = logical_page_id * kShufflePageSize;
        return {start, min(kShufflePageSize, valid_len - start)};
#else
        if (num_pages == 1)
            return {0, valid_len};

        if (num_pages <= kWarmupPages) {
            const uint32_t start_offset = logical_page_id * kShufflePageSize;
            const uint32_t len = start_offset + kShufflePageSize <= valid_len
                                     ? kShufflePageSize
                                     : valid_len - start_offset;
            return {start_offset, len};
        }

        const uint32_t last_start = aligned(valid_len - kShufflePageSize, 128u);
        if (logical_page_id == kWarmupPages - 1)
            return {last_start, valid_len - last_start};
        if (logical_page_id == num_pages - 1) {
            const uint32_t penultimate_start = (num_pages - 2) * kShufflePageSize;
            return {penultimate_start, last_start - penultimate_start};
        }

        uint32_t value = logical_page_id < kWarmupPages - 1 ? logical_page_id : logical_page_id - 1;

        value = (value * 65537u + seed0) % size;
        value = reflect(value, seed1, size);
        const uint32_t page_id = (value * 65521u + seed1) % size;
        return {page_id * kShufflePageSize, kShufflePageSize};
#endif
    }
};

// ---------------------------------------------------------------------------
// Algorithm parameters
// ---------------------------------------------------------------------------
// Scan randomized shuffle pages and select a warmup top-k by radix histograms.
// Later blocks retain values above the current threshold. Full candidate buffers
// merge with the retained top-k and update the threshold before scanning onward.
template <uint32_t kK = 4 * 1024, uint32_t kFilteredCapacity = 4096,
          uint32_t kWarmupPages = 3, uint32_t kNumStages = 3,
          uint32_t kBlockSize = 16 * 1024, uint32_t kShufflePageSize = 2 * 1024,
          uint32_t kBlockSizeBits = 14>
struct TopkSelectConfig {
    static constexpr uint32_t topk_capacity = kK;
    static constexpr uint32_t filtered_capacity = kFilteredCapacity;
    static constexpr uint32_t warmup_pages = kWarmupPages;
    static constexpr uint32_t block_size = kBlockSize;
    static constexpr uint32_t shuffle_page_size = kShufflePageSize;
    static constexpr uint32_t shuffle_page_size_bits =
        __builtin_ctz(kShufflePageSize);  // Base-2 shuffle-page size.
    static constexpr uint32_t block_size_bits = kBlockSizeBits;  // Base-2 scan-block size.
    static constexpr uint32_t num_stages = kNumStages;  // Software pipeline stages.
};

// Rows no longer than the pivot use LowerConfig; longer rows use UpperConfig.
template <uint32_t kPivot, typename kLowerConfig, typename kUpperConfig>
struct TopkSelectPolicyConfig {
    static constexpr uint32_t pivot = kPivot;
    using LowerConfig = kLowerConfig;
    using UpperConfig = kUpperConfig;
};

using Topk512Config = TopkSelectPolicyConfig<
    32832, TopkSelectConfig<512, 4096, 2>, TopkSelectConfig<512, 1536, 2>>;
using Topk1024Config = TopkSelectPolicyConfig<
    36800, TopkSelectConfig<1024, 3072, 3>, TopkSelectConfig<1024, 2560, 3>>;
using Topk4096Config = TopkSelectPolicyConfig<
    10432, TopkSelectConfig<4096, 2560, 4>, TopkSelectConfig<4096, 3072, 4>>;

// ---------------------------------------------------------------------------
// Unified-buffer (UB) memory plan
// ---------------------------------------------------------------------------
// Every offset below is a compile-time constant derived from the algorithm
// parameters. The plan is keyed by the algorithm config instead of
// `Kernel<CONFIG>` because the runtime pivot selects between the lower and
// upper config.
template <typename AlgoConfig, bool kSortedIndex, typename value_t>
struct UnifiedBufferMemoryPlan {
    static constexpr uint32_t kTopkCapacity = AlgoConfig::topk_capacity;
    static constexpr uint32_t kFilteredCapacity = AlgoConfig::filtered_capacity;
    static constexpr uint32_t kWarmupPages = AlgoConfig::warmup_pages;
    static constexpr uint32_t kBlockSize = AlgoConfig::block_size;
    static constexpr uint32_t kShufflePageSize = AlgoConfig::shuffle_page_size;
    static constexpr uint32_t kBlockSizeBits = AlgoConfig::block_size_bits;
    static constexpr uint32_t kNumStages = AlgoConfig::num_stages;

    static_assert(kWarmupPages > 0 && kNumStages > 0);
    static_assert(kNumStages <= 8, "num_stages exceeds the available event IDs");
    static_assert(kWarmupPages * kShufflePageSize - 128 >= kTopkCapacity,
                  "warmup pages cannot hold top-k candidates");
    static_assert(kBlockSize == (uint32_t(1) << kBlockSizeBits),
                  "block size and block size bits must match");
    static_assert(kBlockSize % kShufflePageSize == 0,
                  "block size must contain whole shuffle pages");
    static_assert((kShufflePageSize & (kShufflePageSize - 1)) == 0,
                  "shuffle page size must be a power of two");
    static constexpr uint32_t kShufflePageCapacity = MAX_VOCAB_SIZE / kShufflePageSize;
    static_assert(uint64_t(kShufflePageCapacity) * kShufflePageSize <= (uint64_t(1) << 32),
                  "shuffle page ids cannot reconstruct uint32 indices");
    static_assert(TOPK_COMPACT_PADDING >= VST_VLD_ALIGN_ELEMENTS,
                  "compact padding must cover filtered-count alignment");

    static constexpr uint32_t kWarmupElements = kWarmupPages * kShufflePageSize;
    static constexpr uint32_t kWarmupBytes = kWarmupElements * sizeof(value_t);
    static constexpr uint32_t kCandidateCapacity =
        kTopkCapacity + kBlockSize + kFilteredCapacity;
    static constexpr uint32_t kCandidatePartBytes =
        aligned((kCandidateCapacity + TOPK_COMPACT_PADDING) * sizeof(uint16_t), 32u);
    static constexpr uint32_t kCandidateBytes = 3 * kCandidatePartBytes;
    static constexpr uint32_t kReuseBytes =
        kWarmupBytes > kCandidateBytes ? kWarmupBytes : kCandidateBytes;
    static constexpr uint32_t kInputBytes = kNumStages * kBlockSize * sizeof(value_t);
    static constexpr uint32_t kHistogramBytes = TOPK_HISTOGRAM_BINS * sizeof(uint16_t);
    static constexpr uint32_t kTemporaryPositionBytes =
        aligned(kTopkCapacity * sizeof(uint16_t), 32u);
    static constexpr uint32_t kThresholdBytes = 32;
    static constexpr uint32_t kStateBytes = 32 + 64 * sizeof(uint32_t);
    static constexpr uint32_t kShufflePageIdBytes = kShufflePageCapacity * sizeof(uint16_t);

    // The leading region is deliberately reused by two phases: warmup owns it
    // first; candidate value/low/high own it after warmup selection starts.
    static constexpr uintptr_t kCandidateValueOffset = 0;
    static constexpr uintptr_t kCandidateIndexLowOffset =
        kCandidateValueOffset + kCandidatePartBytes;
    static constexpr uintptr_t kCandidateIndexHighOffset =
        kCandidateIndexLowOffset + kCandidatePartBytes;
    static constexpr uintptr_t kHistogramOffset = kReuseBytes;
    static constexpr uintptr_t kHighHistogramOffset = kHistogramOffset + kHistogramBytes;
    static constexpr uintptr_t kThresholdOffset = kHighHistogramOffset + kHistogramBytes;
    static constexpr uintptr_t kStateOffset = kThresholdOffset + kThresholdBytes;
    static constexpr uintptr_t kTemporaryPositionOffset = kStateOffset + kStateBytes;
    static constexpr uintptr_t kShufflePageIdOffset =
        kTemporaryPositionOffset + kTemporaryPositionBytes;
    static constexpr uintptr_t kMetadataEnd = kShufflePageIdOffset + kShufflePageIdBytes;
    static constexpr uintptr_t kMinInputOffset = (uint32_t(1) << 16) * sizeof(value_t);
    static constexpr uintptr_t kInputOffset =
        kMetadataEnd > kMinInputOffset ? kMetadataEnd : kMinInputOffset;
    static constexpr uintptr_t kUbEnd = kInputOffset + kInputBytes;

    static constexpr uint32_t kSortIndexBytes = kTopkCapacity * sizeof(uint32_t);
    static constexpr uint32_t kSortTemporaryBytes = 512 + 11 * kTopkCapacity;
    static constexpr uintptr_t kSortedIndexOffset = kInputOffset + kSortIndexBytes;
    static constexpr uintptr_t kSortPermutationOffset = kSortedIndexOffset + kSortIndexBytes;
    static constexpr uintptr_t kSortTemporaryOffset = kSortPermutationOffset + kSortIndexBytes;
    static constexpr uintptr_t kSortEnd = kSortTemporaryOffset + kSortTemporaryBytes;

    // Sorting reuses the input staging region after all loads end.
    static_assert(kUbEnd <= TOPK_UB_LIMIT_BYTES, "topk_select UB layout overflow");
    static_assert(!kSortedIndex || kSortIndexBytes <= kInputBytes,
                  "sorted-index source does not fit in reused input staging");
    static_assert(!kSortedIndex || kSortEnd <= TOPK_UB_LIMIT_BYTES,
                  "sorted-index workspace exceeds UB capacity");
};

}  // namespace topk_select_ascend

#include <cstdint>
#include <type_traits>

#include <adv_api/sort/sort.h>
#include <c_api/asc_simd.h>
#include <kernel_operator.h>


using namespace AscendC;

namespace topk_select_ascend {

inline constexpr AscendC::SortConfig kIndexMergeSortConfig{AscendC::SortType::MERGE_SORT, false};

// Accumulate a 256-bin BF16 byte histogram into two 128-lane vectors. For the low byte, only
// values whose high byte matches prefix are counted; kDescending controls the bucket order.
template <bool kHighByte, bool kDescending = false>
__simd_callee__ inline void topk_accumulate_histogram(vector_uint16_t& hist_low,
                                                      vector_uint16_t& hist_high,
                                                      __ubuf__ bfloat16_t* values, uint32_t count,
                                                      vector_uint8_t prefix) {
    constexpr uint32_t kValuesPerRound = 256;

    vector_bool mask_u8 = asc_create_mask_b8(PAT_ALL);
    vector_uint8_t positive_flip, negative_flip;
    asc_duplicate_scalar(positive_flip, uint8_t(kDescending ? 0x7f : 0x80), mask_u8);
    asc_duplicate_scalar(negative_flip, uint8_t(kDescending ? 0x00 : 0xff), mask_u8);
    vector_uint8_t raw_prefix;
    vector_bool negative_prefix;
    if constexpr (!kHighByte) {
        asc_lt_scalar(negative_prefix, prefix, uint8_t(0x80), mask_u8);
        vector_uint8_t prefix_flip;
        asc_select(prefix_flip, negative_flip, positive_flip, negative_prefix);
        asc_xor(raw_prefix, prefix, prefix_flip, mask_u8);
    }
    uint32_t remaining = count;
    const uint32_t rounds = ceil_div(count, kValuesPerRound);
    auto* source = reinterpret_cast<__ubuf__ uint16_t*>(values);
    for (uint32_t round = 0; round < rounds; ++round) {
        vector_uint8_t low_byte, high_byte;
        asc_loadalign_deintlv(
            low_byte, high_byte,
            reinterpret_cast<__ubuf__ uint8_t*>(source + round * kValuesPerRound));

        vector_bool active = asc_update_mask_b8(remaining);
        if constexpr (kHighByte) {
            if constexpr (kDescending) {
                vector_bool nonnegative;
                asc_ge_scalar(nonnegative, reinterpret_cast<vector_int8_t&>(high_byte), int8_t(0),
                         mask_u8);
                // No asc_* C-API exposes MODE_MERGING for vxor; keep the raw intrinsic.
                vxor(high_byte, high_byte, positive_flip, nonnegative, MODE_MERGING);
            } else {
                vector_bool negative;
                asc_lt_scalar(negative, reinterpret_cast<vector_int8_t&>(high_byte), int8_t(0), mask_u8);
                vector_uint8_t high_flip;
                asc_select(high_flip, negative_flip, positive_flip, negative);
                asc_xor(high_byte, high_byte, high_flip, mask_u8);
            }
            asc_cumulative_histogram_bin0(hist_low, high_byte, active);
            asc_cumulative_histogram_bin1(hist_high, high_byte, active);
        } else {
            // No asc_* C-API exposes MODE_MERGING for vxor; keep the raw intrinsic.
            vxor(low_byte, low_byte, negative_flip, negative_prefix, MODE_MERGING);
            vector_bool selected;
            asc_eq(selected, high_byte, raw_prefix, active);
            asc_cumulative_histogram_bin0(hist_low, low_byte, selected);
            asc_cumulative_histogram_bin1(hist_high, low_byte, selected);
        }
    }
}

__simd_callee__ inline void topk_accumulate_nan_count(__ubuf__ bfloat16_t* values, uint32_t count,
                                                       __ubuf__ uint32_t* nan_count,
                                                       bool initialize) {
    constexpr uint32_t kValuesPerRound = 128;
    vector_bool mask_u16 = asc_create_mask_b16(PAT_ALL);
    vector_bool all_not_nan = mask_u16;
    uint32_t remaining = count;
    auto* values_ptr = values;
    for (uint32_t offset = 0; offset < count; offset += kValuesPerRound) {
        vector_bool active = asc_update_mask_b16(remaining);
        vector_bfloat16_t value;
        asc_loadalign_postupdate(value, values_ptr, static_cast<int32_t>(kValuesPerRound));
        vector_bool not_nan;
        asc_eq(not_nan, value, value, active);
        vector_bool round_not_nan;
        asc_select(round_not_nan, not_nan, mask_u16, active);
        asc_select(all_not_nan, round_not_nan, all_not_nan, all_not_nan);
    }
    vector_bool has_nan;
    asc_not(has_nan, all_not_nan, mask_u16);
    vector_uint16_t nan_as_u16;
    asc_duplicate_scalar(nan_as_u16, uint16_t(1), has_nan);
    vector_uint32_t current_nan_count;
    asc_reduce_sum(current_nan_count, nan_as_u16, mask_u16);
    asc_duplicate(current_nan_count, current_nan_count, asc_create_mask_b32(PAT_ALL));
    vector_uint32_t accumulated;
    if (initialize)
        asc_duplicate_scalar(accumulated, uint32_t(0), asc_create_mask_b32(PAT_ALL));
    else
        asc_loadalign_brc(accumulated, nan_count);
    asc_add(accumulated, accumulated, current_nan_count, asc_create_mask_b32(PAT_ALL));
    asc_storealign(nan_count, accumulated, asc_create_mask_b32(PAT_ALL));
}

// Find the first bucket whose cumulative histogram count reaches rank, then broadcast its index.
[[maybe_unused]]
__simd_callee__ inline void topk_find_bucket(vector_uint16_t& bucket, vector_uint16_t hist_low,
                                             vector_uint16_t hist_high, vector_uint16_t rank) {
    vector_bool mask = asc_create_mask_b16(PAT_ALL);
    vector_bool found_low, found_high;
    asc_ge(found_low, hist_low, rank, mask);
    asc_ge(found_high, hist_high, rank, mask);

    vector_int16_t index_low_s16, index_high_s16;
    asc_arange(index_low_s16, int16_t(0));
    asc_arange(index_high_s16, int16_t(128));
    vector_uint16_t not_found, candidate_low, candidate_high, candidate;
    asc_duplicate_scalar(not_found, uint16_t(0xffff), mask);
    asc_select(candidate_low, reinterpret_cast<vector_uint16_t&>(index_low_s16), not_found, found_low);
    asc_select(candidate_high, reinterpret_cast<vector_uint16_t&>(index_high_s16), not_found, found_high);
    asc_min(candidate, candidate_low, candidate_high, mask);
    asc_reduce_min(bucket, candidate, mask);
    asc_duplicate(bucket, bucket, mask);
}

// Reconstruct the position within the input row from the split virtual index, then apply
// output_idx_offset to produce the final output index:
// x = index_low | (index_high << 16)
// input_row_index = shuffle_page_ids[x >> shuffle_page_size_bits] * 128
//                   + x % shuffle_page_size
// output_index = input_row_index + output_idx_offset
template <typename Config>
__simd_callee__ inline void topk_restore_index(vector_uint16_t index_low,
                                                vector_uint16_t index_high,
                                                __ubuf__ uint16_t* shuffle_page_ids,
                                                __ubuf__ int32_t* destination, uint32_t offset,
                                                int32_t output_idx_offset, vector_bool mask) {
    constexpr uint32_t kShufflePageSizeBits = Config::shuffle_page_size_bits;
    constexpr int16_t kPageIdHighShift = 16 - kShufflePageSizeBits;
    vector_uint16_t page_in_low, page_from_high, virtual_page_id, physical_page_id;
    asc_shiftright_scalar(page_in_low, index_low, static_cast<int16_t>(kShufflePageSizeBits), mask);
    asc_shiftleft_scalar(page_from_high, index_high, kPageIdHighShift, mask);
    asc_or(virtual_page_id, page_from_high, page_in_low, mask);
    asc_gather(physical_page_id, shuffle_page_ids, virtual_page_id, mask);
    asc_shiftleft_scalar(index_low, index_low, kPageIdHighShift, mask);
    asc_shiftright_scalar(index_low, index_low, kPageIdHighShift, mask);

    vector_uint16_t zero, offset0, offset1, base0, base1;
    asc_duplicate_scalar(zero, uint16_t(0), mask);
    asc_intlv(offset0, offset1, index_low, zero);
    asc_intlv(base0, base1, physical_page_id, zero);

    vector_uint32_t result0, result1;
    asc_shiftleft_scalar(result0, reinterpret_cast<vector_uint32_t&>(base0), int16_t(7), asc_create_mask_b32(PAT_ALL));
    asc_shiftleft_scalar(result1, reinterpret_cast<vector_uint32_t&>(base1), int16_t(7), asc_create_mask_b32(PAT_ALL));
    asc_add(result0, result0, reinterpret_cast<vector_uint32_t&>(offset0), asc_create_mask_b32(PAT_ALL));
    asc_add(result1, result1, reinterpret_cast<vector_uint32_t&>(offset1), asc_create_mask_b32(PAT_ALL));
    vector_int32_t index_offset;
    asc_duplicate_scalar(index_offset, output_idx_offset, asc_create_mask_b32(PAT_ALL));
    asc_add(reinterpret_cast<vector_int32_t&>(result0), reinterpret_cast<vector_int32_t&>(result0),
         index_offset, asc_create_mask_b32(PAT_ALL));
    asc_add(reinterpret_cast<vector_int32_t&>(result1), reinterpret_cast<vector_int32_t&>(result1),
         index_offset, asc_create_mask_b32(PAT_ALL));
    vector_bool mask0, mask1;
    asc_intlv_b16(mask0, mask1, mask, asc_create_mask_b16(PAT_ALLF));
    asc_storealign(destination + offset, reinterpret_cast<vector_int32_t&>(result0), mask0);
    asc_storealign(destination + offset + 64, reinterpret_cast<vector_int32_t&>(result1), mask1);
}

template <typename Config>
__simd_vf__ inline void topk_prepare_index(__ubuf__ uint16_t* index_low,
                                           __ubuf__ uint16_t* index_high,
                                           __ubuf__ uint16_t* shuffle_page_ids,
                                            __ubuf__ int32_t* prepared_index,
                                            __ubuf__ int32_t* destination, uint32_t topk,
                                            uint32_t valid_count, bool restore_index,
                                            int32_t output_idx_offset) {
    constexpr uint32_t kValuesPerReg = 128;
    constexpr uint32_t kIndicesPerReg = 64;
    if (restore_index) {
        uint32_t remaining = topk;
        auto* index_low_ptr = index_low;
        auto* index_high_ptr = index_high;
        for (uint32_t offset = 0; offset < topk; offset += kValuesPerReg) {
            vector_bool active = asc_update_mask_b16(remaining);
            vector_uint16_t low, high;
            asc_loadalign_postupdate(low, index_low_ptr, static_cast<int32_t>(kValuesPerReg));
            asc_loadalign_postupdate(high, index_high_ptr, static_cast<int32_t>(kValuesPerReg));
            topk_restore_index<Config>(low, high, shuffle_page_ids, destination, offset,
                                       output_idx_offset, active);
        }
    } else {
        uint32_t remaining = topk;
        uint32_t valid_remaining = valid_count;
        auto* prepared_index_ptr = prepared_index;
        for (uint32_t offset = 0; offset < topk; offset += kIndicesPerReg) {
            vector_bool active = asc_update_mask_b32(remaining);
            vector_bool valid = asc_update_mask_b32(valid_remaining);
            vector_int32_t index;
            asc_loadalign_postupdate(index, prepared_index_ptr,
                                     static_cast<int32_t>(kIndicesPerReg));
            vector_int32_t index_offset;
            asc_duplicate_scalar(index_offset, output_idx_offset, active);
            // No asc_* C-API exposes MODE_MERGING for vadd; keep the raw intrinsic.
            vadd(index, index, index_offset, valid, MODE_MERGING);
            asc_storealign(destination + offset, index, active);
        }
    }
}

// Accumulate every value that has entered the buffer into the high-byte histogram without
// clearing it, which still yields the correct high-byte bucket. On each rebuild, only newly
// added values in the filtered buffer are accumulated. Clamp counters to avoid overflow.
[[maybe_unused]]
__simd_vf__ inline void topk_build_high_histogram(
    __ubuf__ bfloat16_t* values, uint32_t count, __ubuf__ uint16_t* histogram, bool initialize,
    uint32_t keep_count, __ubuf__ uint32_t* nan_count) {
    vector_bool mask_u16 = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t hist_low, hist_high;
    if (initialize) {
        asc_duplicate_scalar(hist_low, uint16_t(0), mask_u16);
        asc_duplicate_scalar(hist_high, uint16_t(0), mask_u16);
    } else {
        asc_loadalign(hist_low, histogram);
        asc_loadalign(hist_high, histogram + 128);
    }
    vector_uint8_t unused_prefix;
    topk_accumulate_histogram<true, true>(hist_low, hist_high, values, count, unused_prefix);
    topk_accumulate_nan_count(values, count, nan_count, initialize);
    vector_uint16_t counter_limit;
    asc_duplicate_scalar(counter_limit, static_cast<uint16_t>(keep_count + 1), mask_u16);
    asc_min(hist_low, hist_low, counter_limit, mask_u16);
    asc_min(hist_high, hist_high, counter_limit, mask_u16);
    asc_storealign(histogram, hist_low, mask_u16);
    asc_storealign(histogram + 128, hist_high, mask_u16);
}

[[maybe_unused]]
__simd_vf__ inline void topk_get_sorted_value(
    __ubuf__ bfloat16_t* destination_value, __ubuf__ bfloat16_t* source_value,
    __ubuf__ uint32_t* permutation, uint32_t topk) {
    constexpr uint32_t kValuesPerReg = 64;
    uint32_t remaining = topk;
    auto* permutation_ptr = permutation;
    for (uint32_t offset = 0; offset < topk; offset += kValuesPerReg) {
        uint32_t count = min(remaining, kValuesPerReg);
        remaining -= count;
        vector_bool mask = asc_update_mask_b16(count);
        vector_uint32_t position_u32;
        vector_uint16_t position;
        asc_loadalign_postupdate(position_u32, permutation_ptr,
                                 static_cast<int32_t>(kValuesPerReg));
        asc_pack_to_low(position, position_u32);
        vector_bfloat16_t value;
        asc_gather(value, source_value, position, mask);
        asc_storealign(destination_value + offset, value, mask);
    }
}

// During warmup, select the initial top-k candidates and establish the threshold.
// In subsequent scan rounds, append values satisfying !(value <= threshold) to the filtered
// buffer. This deliberately selects every NaN so it is retained and detected.
// When the filtered buffer exceeds the safe trigger or on the final round, reduce it to k
// candidates and update the threshold. Split virtual indices are carried with the candidates;
// topk_prepare_index restores the real indices later.
template <typename Config, bool kIsWarmup, bool kGenerateIndex = false,
          uint32_t kGeneratedIndexCapacity = 0, bool kFinalize = false>
__simd_vf__ inline void topk_select_candidates(
    __ubuf__ bfloat16_t* source_value, __ubuf__ uint16_t* source_index_low,
    __ubuf__ uint16_t* source_index_high, uint32_t source_count,
    __ubuf__ bfloat16_t* destination_value, __ubuf__ uint16_t* destination_index_low,
    __ubuf__ uint16_t* destination_index_high, __ubuf__ uint16_t* temporary_position,
    __ubuf__ uint16_t* histogram, __ubuf__ uint16_t* high_histogram, __ubuf__ uint16_t* threshold,
    uint32_t keep_count, __ubuf__ uint32_t* nan_count,
    __ubuf__ uint32_t* filtered_count = nullptr, uint32_t safe_trigger = 0,
    __ubuf__ bfloat16_t* filter_source = nullptr, uint32_t filter_source_count = 0,
    uint32_t filter_index_base = 0) {
    if constexpr (!kIsWarmup) {
        source_count = filtered_count[0];
    }
    // A scan round first appends the low indices (the low 2 bytes of each index) of values above
    // the threshold to the filtered buffer. All values in the same block share one high index, so
    // gather their values by low index, fill in that high index, and pad the result to 32B for
    // subsequent vector loads/stores.
    if constexpr (!kIsWarmup) {
        constexpr uint32_t kFilterValuesPerReg = 128;
        const uint32_t destination_count = source_count;
        vector_bool filter_mask_u16 = asc_create_mask_b16(PAT_ALL);
        auto* index_low_output = destination_index_low + destination_count;
        vector_store_unalign index_low_state;
        asc_squeeze_and_storeunalign_init();
        vector_uint16_t threshold_bits;
        asc_loadalign_brc(threshold_bits, threshold);
        const uint32_t virtual_index_base = filter_index_base;
        auto* filter_source_ptr = filter_source;

        vector_uint16_t index_low, packed_low;
        for (uint32_t offset = 0; offset < filter_source_count; offset += kFilterValuesPerReg) {
            vector_bfloat16_t value;
            asc_loadalign_postupdate(value, filter_source_ptr,
                                     static_cast<int32_t>(kFilterValuesPerReg));
            vector_bool selected;
            vector_bool less_equal;
            asc_le(less_equal, value, reinterpret_cast<vector_bfloat16_t&>(threshold_bits),
                    filter_mask_u16);
#if defined(PREFILL_FP32_HEAD_SUM)
            // A sequential scan can end at any BF16 lane. Exclude stale UB
            // values beyond the final logical key before compacting indices.
            uint32_t remaining_keys = filter_source_count - offset;
            asc_not(selected, less_equal, asc_update_mask_b16(remaining_keys));
#else
            asc_not(selected, less_equal, filter_mask_u16);
#endif
            asc_arange(reinterpret_cast<vector_int16_t&>(index_low),
                static_cast<int16_t>(virtual_index_base + offset));
            asc_squeeze_and_storeunalign(index_low_output, packed_low, index_low_state, index_low,
                                          selected);
        }
        asc_squeeze_and_storeunalign_finalize(index_low_output, index_low_state);
        auto* count_scratch = reinterpret_cast<__ubuf__ uint32_t*>(histogram);
        // asc_get_squeeze_status() is __aicore__-only and cannot be called from a SIMD VF,
        // so the AR status read stays a raw intrinsic.
        sprsts(SPR_AR, count_scratch, 0);
        asc_mem_bar(VST_LD);
        asc_mem_bar(VST_VLD);

        source_count = destination_count + count_scratch[0] / sizeof(uint16_t);
        uint32_t remaining = source_count - destination_count;
        auto* gather_base = filter_source - static_cast<uint16_t>(virtual_index_base);
        vector_uint16_t index_high;
        asc_duplicate_scalar(index_high, static_cast<uint16_t>(virtual_index_base >> 16), filter_mask_u16);

        auto* index_low_in_ptr = destination_index_low + destination_count;
        auto* destination_value_out_ptr = destination_value + destination_count;
        auto* destination_index_high_out_ptr = destination_index_high + destination_count;
        uint32_t offset = destination_count;
        for (; remaining >= kFilterValuesPerReg;
             offset += kFilterValuesPerReg, remaining -= kFilterValuesPerReg) {
            vector_uint16_t current_index_low;
            vector_bfloat16_t gathered_value;
            asc_loadalign_postupdate(current_index_low, index_low_in_ptr,
                                     static_cast<int32_t>(kFilterValuesPerReg));
            asc_gather(gathered_value, gather_base, current_index_low, filter_mask_u16);
            asc_storealign_postupdate(destination_value_out_ptr, gathered_value,
                                      static_cast<int32_t>(kFilterValuesPerReg), filter_mask_u16);
            asc_storealign_postupdate(destination_index_high_out_ptr, index_high,
                                      static_cast<int32_t>(kFilterValuesPerReg), filter_mask_u16);
        }
        if (remaining != 0) {
            uint32_t aligned_remaining = aligned(remaining, VST_VLD_ALIGN_ELEMENTS);
            vector_bool tail = asc_update_mask_b16(remaining);
            vector_bool aligned_tail = asc_update_mask_b16(aligned_remaining);
            vector_uint16_t current_index_low;
            vector_bfloat16_t gathered_value;
            asc_loadalign(current_index_low, destination_index_low + offset);
            asc_gather(gathered_value, gather_base, current_index_low, tail);
            vector_uint16_t padding_value;
            asc_duplicate_scalar(padding_value, uint16_t(0xff80), filter_mask_u16);
            asc_select(reinterpret_cast<vector_uint16_t&>(gathered_value),
                 reinterpret_cast<vector_uint16_t&>(gathered_value), padding_value, tail);
            asc_storealign(destination_value + offset, gathered_value, aligned_tail);
            asc_storealign(destination_index_high + offset, index_high, tail);
            source_count = aligned(source_count, VST_VLD_ALIGN_ELEMENTS);
        }
    }
    if (kIsWarmup || source_count > safe_trigger || kFinalize) {
        if constexpr (!kIsWarmup)
            asc_mem_bar(VST_VLD);
        vector_bool mask_u16 = asc_create_mask_b16(PAT_ALL);
        vector_uint16_t hist_low, hist_high;
        asc_duplicate_scalar(hist_low, uint16_t(0), mask_u16);
        asc_duplicate_scalar(hist_high, uint16_t(0), mask_u16);
        // For radix selection, maintain a clamped high-byte histogram of all values scanned so far.
        // Each rebuild adds only the newly appended filtered values; values discarded from the
        // candidate buffer are intentionally not removed. This historical histogram determines the
        // global high-byte threshold bucket.
        asc_loadalign(hist_low, high_histogram);
        asc_loadalign(hist_high, high_histogram + TOPK_HISTOGRAM_BINS / 2);
        if constexpr (!kIsWarmup) {
            const uint32_t histogram_begin = aligned(keep_count, VST_VLD_ALIGN_ELEMENTS);
            if (source_count > histogram_begin) {
                vector_uint8_t unused_prefix;
                topk_accumulate_histogram<true, true>(
                    hist_low, hist_high, source_value + histogram_begin,
                    source_count - histogram_begin, unused_prefix);
                topk_accumulate_nan_count(source_value + histogram_begin,
                                          source_count - histogram_begin, nan_count, false);
                vector_uint16_t counter_limit;
                asc_duplicate_scalar(counter_limit, static_cast<uint16_t>(keep_count + 1), mask_u16);
                asc_min(hist_low, hist_low, counter_limit, mask_u16);
                asc_min(hist_high, hist_high, counter_limit, mask_u16);
                asc_storealign(high_histogram, hist_low, mask_u16);
                asc_storealign(high_histogram + TOPK_HISTOGRAM_BINS / 2, hist_high, mask_u16);
            }
        }

        // Radix-select the BF16 threshold from the high- and low-byte histograms, then compute how
        // many values equal to it must be kept. This runs only once per rebuild, so these SIMD
        // operations are not aggressively optimized.
        vector_uint16_t rank, high_bucket;
        asc_duplicate_scalar(rank, static_cast<uint16_t>(keep_count), mask_u16);
        topk_find_bucket(high_bucket, hist_low, hist_high, rank);

        vector_uint16_t previous_count, zero;
        asc_duplicate_scalar(zero, uint16_t(0), mask_u16);
        vector_uint16_t one, lane_mask, scratch, bucket_lane;
        asc_duplicate_scalar(one, uint16_t(1), mask_u16);
        asc_duplicate_scalar(lane_mask, uint16_t(127), mask_u16);
        // Locate high_bucket - 1 in the two 128-lane histogram vectors.
        asc_add_scalar(bucket_lane, high_bucket, uint16_t(-1), mask_u16);
        asc_and(bucket_lane, bucket_lane, lane_mask, mask_u16);
        vector_bool bucket_condition;
        // Select its half and extract the cumulative count from its lane.
        asc_le_scalar(bucket_condition, high_bucket, uint16_t(128), mask_u16);
        asc_select(scratch, hist_low, hist_high, bucket_condition);
        asc_gather(previous_count, scratch, bucket_lane);
        // previous_count = high_bucket == 0 ? 0 : histogram[high_bucket - 1]
        asc_eq_scalar(bucket_condition, high_bucket, uint16_t(0), mask_u16);
        asc_select(previous_count, zero, previous_count, bucket_condition);
        // rank -= previous_count
        asc_sub(rank, rank, previous_count, mask_u16);
        // high_prefix = 0xff - high_bucket
        asc_duplicate_scalar(scratch, uint16_t(0xff), mask_u16);
        asc_sub(high_bucket, scratch, high_bucket, mask_u16);

        vector_uint8_t high_prefix, unused_high_byte;
        asc_deintlv(high_prefix, unused_high_byte, reinterpret_cast<vector_uint8_t&>(high_bucket),
                reinterpret_cast<vector_uint8_t&>(high_bucket));
        asc_duplicate_scalar(hist_low, uint16_t(0), mask_u16);
        asc_duplicate_scalar(hist_high, uint16_t(0), mask_u16);
        topk_accumulate_histogram<false>(hist_low, hist_high, source_value, source_count,
                                         high_prefix);

        vector_uint16_t low_bucket, threshold_key;
        vector_uint16_t high_bucket_count;
        // low_rank = histogram[255] - rank + 1
        // low_bucket = first b where histogram[b] >= low_rank
        asc_duplicate_highest(high_bucket_count, hist_high, mask_u16);
        asc_sub(rank, high_bucket_count, rank, mask_u16);
        asc_add(rank, rank, one, mask_u16);
        topk_find_bucket(low_bucket, hist_low, hist_high, rank);
        vector_uint16_t pivot_low_count, greater_count, equal_limit;
        // greater_count = previous_count + histogram[255] - histogram[low_bucket]
        // equal_limit = keep_count - greater_count
        asc_and(bucket_lane, low_bucket, lane_mask, mask_u16);
        asc_lt_scalar(bucket_condition, low_bucket, uint16_t(128), mask_u16);
        asc_select(scratch, hist_low, hist_high, bucket_condition);
        asc_gather(pivot_low_count, scratch, bucket_lane);

        asc_sub(rank, high_bucket_count, pivot_low_count, mask_u16);
        asc_add(greater_count, previous_count, rank, mask_u16);
        asc_duplicate_scalar(rank, static_cast<uint16_t>(keep_count), mask_u16);
        asc_sub(equal_limit, rank, greater_count, mask_u16);

        // threshold_key = (high_bucket << 8) | low_bucket
        // threshold_key ^= high_bucket >= 0x80 ? 0x8000 : 0xffff
        asc_shiftleft_scalar(threshold_key, high_bucket, int16_t(8), mask_u16);
        asc_or(threshold_key, threshold_key, low_bucket, mask_u16);
        asc_ge_scalar(bucket_condition, high_bucket, uint16_t(0x80), mask_u16);
        asc_duplicate_scalar(lane_mask, uint16_t(0x8000), mask_u16);
        asc_duplicate_scalar(scratch, uint16_t(0xffff), mask_u16);
        asc_select(scratch, lane_mask, scratch, bucket_condition);
        asc_xor(threshold_key, threshold_key, scratch, mask_u16);
        asc_storealign(threshold, threshold_key, asc_create_mask_b16(PAT_VL1));

        constexpr uint32_t kValuesPerReg = 128;
        vector_bool threshold_negative;
        asc_lt_scalar(threshold_negative, reinterpret_cast<vector_int16_t&>(threshold_key), int16_t(0),
                 mask_u16);
        vector_uint16_t compare_mask, negative_compare_mask;
        asc_duplicate_scalar(compare_mask, uint16_t(0), mask_u16);
        asc_duplicate_scalar(negative_compare_mask, uint16_t(0x7fff), mask_u16);
        asc_select(compare_mask, negative_compare_mask, compare_mask, threshold_negative);
        vector_uint16_t threshold_compare;
        asc_xor(threshold_compare, threshold_key, compare_mask, mask_u16);

        // Collect the positions of k candidates from the top-k/filtered buffer: all values above
        // the threshold and the required number equal to it. These positions are then used to
        // gather the values and their low/high indices.
        vector_uint16_t equal_seen = zero;
        auto* position_output = temporary_position;
        vector_store_unalign position_state;
        asc_squeeze_and_storeunalign_init();
        uint32_t remaining = source_count;
        auto* source_value_ptr = source_value;
        vector_uint16_t position;
        asc_arange(reinterpret_cast<vector_int16_t&>(position), static_cast<int16_t>(0));
        for (uint32_t offset = 0; offset < source_count; offset += kValuesPerReg) {
            vector_bool active = asc_update_mask_b16(remaining);
            vector_bfloat16_t value;
            asc_loadalign_postupdate(value, source_value_ptr, static_cast<int32_t>(kValuesPerReg));
            vector_uint16_t value_compare;
            // Compare value > threshold (with +0 > -0). Let mask = threshold >= 0 ? 0 : 0x7fff,
            // value_compare = reinterpret<int16>(value) ^ mask, and
            // threshold_compare = reinterpret<int16>(threshold) ^ mask. For finite BF16 values,
            // value > threshold iff value_compare > threshold_compare, with +0 ordered above -0.
            asc_xor(value_compare, reinterpret_cast<vector_uint16_t&>(value), compare_mask, active);
            vector_bool greater, equal;
            asc_gt(greater, reinterpret_cast<vector_int16_t&>(value_compare),
                    reinterpret_cast<vector_int16_t&>(threshold_compare), active);
            asc_eq(equal, reinterpret_cast<vector_int16_t&>(value_compare),
                    reinterpret_cast<vector_int16_t&>(threshold_compare), active);
            vector_uint16_t equal_prefix = zero;
            asc_unsqueeze(equal_prefix, equal);
            // No asc_* C-API exposes MODE_MERGING for vadd; keep the raw intrinsic.
            vadd(equal_prefix, equal_prefix, one, equal, MODE_MERGING);
            asc_add(equal_prefix, equal_prefix, equal_seen, mask_u16);
            vector_bool take_equal;
            asc_ge(take_equal, equal_limit, equal_prefix, equal);
            vector_bool selected;
            asc_or(selected, greater, take_equal, active);
            vector_uint16_t packed_position;
            asc_squeeze_and_storeunalign(position_output, packed_position, position_state, position,
                                          selected);
            asc_duplicate_highest(equal_seen, equal_prefix, mask_u16);
            asc_add_scalar(position, position, static_cast<uint16_t>(kValuesPerReg), mask_u16);
        }
        asc_squeeze_and_storeunalign_finalize(position_output, position_state);
        asc_mem_bar(VST_VLD);

        remaining = keep_count;
        vector_uint16_t index_high;
        if constexpr (kGenerateIndex) {
            static_assert(kGeneratedIndexCapacity <= (uint32_t(1) << 16),
                          "generated virtual index high must be zero");
            asc_duplicate_scalar(index_high, uint16_t(0), mask_u16);
        }
        auto* temporary_position_ptr = temporary_position;
        auto* keep_destination_value_ptr = destination_value;
        auto* keep_destination_index_low_ptr = destination_index_low;
        auto* keep_destination_index_high_ptr = destination_index_high;
        for (uint32_t offset = 0; offset < keep_count; offset += kValuesPerReg) {
            vector_bool mask = asc_update_mask_b16(remaining);
            vector_uint16_t index_low;
            asc_loadalign_postupdate(index_low, temporary_position_ptr,
                                     static_cast<int32_t>(kValuesPerReg));
            vector_bfloat16_t value;
            asc_gather(value, source_value, index_low, mask);
            if (offset + kValuesPerReg > keep_count) {
                vector_int16_t lane;
                asc_arange(lane, static_cast<int16_t>(offset));
                vector_bool out_of_bounds;
                asc_ge_scalar(out_of_bounds, lane, static_cast<int16_t>(keep_count), mask_u16);
                vector_uint16_t padding;
                asc_duplicate_scalar(padding, uint16_t(0x7fff), mask_u16);
                asc_select(reinterpret_cast<vector_uint16_t&>(value), padding,
                     reinterpret_cast<vector_uint16_t&>(value), out_of_bounds);
            }
            asc_storealign_postupdate(keep_destination_value_ptr, value,
                                      static_cast<int32_t>(kValuesPerReg), mask_u16);
            if constexpr (!kGenerateIndex) {
                asc_gather(index_high, source_index_high, index_low, mask);
                asc_gather(index_low, source_index_low, index_low, mask);
            }
            asc_storealign_postupdate(keep_destination_index_low_ptr, index_low,
                                      static_cast<int32_t>(kValuesPerReg), mask);
            asc_storealign_postupdate(keep_destination_index_high_ptr, index_high,
                                      static_cast<int32_t>(kValuesPerReg), mask);
        }
        const uint32_t aligned_keep_count = aligned(keep_count, VST_VLD_ALIGN_ELEMENTS);
        const uint32_t aligned_offset =
            keep_count / VST_VLD_ALIGN_ELEMENTS * VST_VLD_ALIGN_ELEMENTS;
        uint32_t valid_count = keep_count - aligned_offset;
        uint32_t store_count = aligned_keep_count - aligned_offset;
        vector_bool valid_mask = asc_update_mask_b16(valid_count);
        vector_bool store_mask = asc_update_mask_b16(store_count);
        vector_uint16_t value, padding_value;
        asc_mem_bar(VST_VLD);
        asc_loadalign(value, reinterpret_cast<__ubuf__ uint16_t*>(destination_value) + aligned_offset);
        asc_duplicate_scalar(padding_value, uint16_t(0xffff), asc_create_mask_b16(PAT_ALL));
        asc_select(value, value, padding_value, valid_mask);
        asc_storealign(reinterpret_cast<__ubuf__ uint16_t*>(destination_value) + aligned_offset, value, store_mask);
        if constexpr (!kIsWarmup)
            source_count = aligned_keep_count;
    }
    if constexpr (!kIsWarmup)
        filtered_count[0] = source_count;
}

// The pool publisher owns complete-row IDs. Preserve DeepSelect's BF16 NaN
// guard when a caller supplies scores directly to the mixed-length pool API.
__simd_vf__ inline void check_pool_scores(__ubuf__ bfloat16_t* values, uint32_t count,
                                         __ubuf__ uint32_t* nan_count) {
    topk_accumulate_nan_count(values, count, nan_count, true);
}

// Prepare the output directly when the number of valid elements does not exceed top-k.
template <bool kReturnValue>
__simd_vf__ inline void topk_prepare_short_row(__ubuf__ bfloat16_t* source,
                                               __ubuf__ bfloat16_t* dst_value,
                                               __ubuf__ int32_t* dst_index, uint32_t valid_count,
                                               uint32_t topk, uint16_t value_fill_bits,
                                                int32_t index_fill,
                                                __ubuf__ uint32_t* nan_count) {
    constexpr uint32_t kValuesPerReg = 128;
    constexpr uint32_t kIndicesPerReg = 64;
    topk_accumulate_nan_count(source, valid_count, nan_count, true);
    if constexpr (kReturnValue) {
        vector_bool mask = asc_create_mask_b16(PAT_ALL);
        auto* source_ptr = source;
        auto* dst_value_out_ptr = dst_value;
        for (uint32_t offset = 0; offset < topk; offset += kValuesPerReg) {
            uint32_t store_count = min(topk - offset, kValuesPerReg);
            vector_bool store_mask = asc_update_mask_b16(store_count);
            vector_bfloat16_t value;
            if (offset < valid_count) {
                uint32_t valid = min(valid_count - offset, kValuesPerReg);
                const bool needs_fill = valid < kValuesPerReg;
                vector_bool valid_mask = asc_update_mask_b16(valid);
                asc_loadalign_postupdate(value, source_ptr, static_cast<int32_t>(kValuesPerReg));
                if (needs_fill) {
                    vector_uint16_t fill;
                    asc_duplicate_scalar(fill, value_fill_bits, mask);
                    asc_select(reinterpret_cast<vector_uint16_t&>(value),
                         reinterpret_cast<vector_uint16_t&>(value), fill, valid_mask);
                }
            } else {
                asc_duplicate_scalar(reinterpret_cast<vector_uint16_t&>(value), value_fill_bits, mask);
            }
            asc_storealign_postupdate(dst_value_out_ptr, value,
                                      static_cast<int32_t>(kValuesPerReg), store_mask);
        }
    }

    vector_bool mask = asc_create_mask_b32(PAT_ALL);
    auto* dst_index_out_ptr = dst_index;
    for (uint32_t offset = 0; offset < topk; offset += kIndicesPerReg) {
        uint32_t store_count = min(topk - offset, kIndicesPerReg);
        vector_bool store_mask = asc_update_mask_b32(store_count);
        vector_int32_t index;
        if (offset < valid_count) {
            uint32_t valid = min(valid_count - offset, kIndicesPerReg);
            const bool needs_fill = valid < kIndicesPerReg;
            vector_bool valid_mask = asc_update_mask_b32(valid);
            asc_arange(index, static_cast<int32_t>(offset));
            if (needs_fill) {
                vector_int32_t fill;
                asc_duplicate_scalar(fill, index_fill, mask);
                asc_select(index, index, fill, valid_mask);
            }
        } else {
            asc_duplicate_scalar(index, index_fill, mask);
        }
        asc_storealign_postupdate(dst_index_out_ptr, index,
                                  static_cast<int32_t>(kIndicesPerReg), store_mask);
    }
}

struct TopkOutputStore {
    template <typename output_idx_t>
    __aicore__ inline void operator()(__gm__ output_idx_t* destination,
                                      __ubuf__ output_idx_t* source, uint32_t topk) const {
        copy_ubuf_to_gm_align_v2(
            destination, source, 0, 1, topk * sizeof(output_idx_t),
            static_cast<uint8_t>(ST_L2CacheType::L2_CACHE_HINT_NORMAL_FV),
            topk * sizeof(output_idx_t), topk * sizeof(output_idx_t));
    }
};

// The FP32 merge sorter operates on complete 32-index groups.
__simd_vf__ inline void topk_pad_index_sort(__ubuf__ int32_t* tail, uint32_t valid) {
    vector_int32_t index, padding;
    asc_loadalign(index, tail);
    asc_duplicate_scalar(padding, int32_t(MAX_VOCAB_SIZE), asc_create_mask_b32(PAT_ALL));
    vector_bool keep = asc_update_mask_b32(valid);
    asc_select(index, index, padding, keep);
    uint32_t group = 32;
    asc_storealign(tail, index, asc_update_mask_b32(group));
}

// The selected physical indices are distinct. Mark their positions in the released
// selection scratch, then emit them in ascending order directly into the index buffer.
__simd_vf__ inline void topk_compact_sorted_indices(__ubuf__ int32_t* selected, uint32_t topk,
                                                   uint32_t valid_len) {
    constexpr uint32_t kLanes = 64;
    auto* flags = reinterpret_cast<__ubuf__ uint32_t*>(0);
    const auto full = pset_b32(PAT_ALL);
    vector_uint32_t zero, one, indices, flag;
    vdup(zero, 0u, full, MODE_ZEROING);
    vdup(one, 1u, full, MODE_ZEROING);
    const uint16_t flag_chunks = ceil_div(valid_len, kLanes);
    mem_bar(VLD_VST);
    for (uint16_t chunk = 0; chunk < flag_chunks; ++chunk) {
        vsts(zero, flags, chunk * kLanes, NORM_B32, full);
    }
    mem_bar(VST_VST);
    mem_bar(VST_VLD);
    for (uint16_t chunk = 0; chunk < ceil_div(topk, kLanes); ++chunk) {
        uint32_t remaining = topk - chunk * kLanes;
        const auto active = plt_b32(remaining, POST_UPDATE);
        vlds(indices, reinterpret_cast<__ubuf__ uint32_t*>(selected), chunk * kLanes, NORM);
        vscatter(one, flags, indices, active);
    }
    mem_bar(VST_VLD);
    vector_store_unalign state;
    vector_int32_t positions, packed;
    asc_squeeze_and_storeunalign_init();
    for (uint16_t chunk = 0; chunk < flag_chunks; ++chunk) {
        vector_bool present;
        vlds(flag, flags, chunk * kLanes, NORM);
        vcmp_eq(present, flag, one, full);
        asc_arange(positions, static_cast<int32_t>(chunk * kLanes));
        asc_squeeze_and_storeunalign(selected, packed, state, positions, present);
    }
    asc_squeeze_and_storeunalign_finalize(selected, state);
}

template <typename Config, bool kSortedIndex, typename value_t,
          typename output_idx_t, bool kCompleteRows, typename OutputStore = TopkOutputStore>
__aicore__ inline void topk_select_run(uint32_t valid_len, uint32_t topk, __gm__ value_t* row_in,
                                       __gm__ value_t* row_out_value,
                                       __gm__ output_idx_t* row_out_index, bool return_value,
                                       __gm__ output_idx_t* row_output_idx_offset,
                                       output_idx_t idx_oob_fill,
                                       uint16_t value_oob_fill_bits,
                                       OutputStore output_store = {}) {
    using Plan = UnifiedBufferMemoryPlan<Config, kSortedIndex, value_t>;
    constexpr uint32_t kTopkCapacity = Plan::kTopkCapacity;
    constexpr uint32_t kFilteredCapacity = Plan::kFilteredCapacity;
    constexpr uint32_t kWarmupPages = Plan::kWarmupPages;
    constexpr uint32_t kBlockSize = Plan::kBlockSize;
    constexpr uint32_t kShufflePageSize = Plan::kShufflePageSize;
    constexpr uint32_t kNumStages = Plan::kNumStages;
    constexpr uint32_t kWarmupElements = Plan::kWarmupElements;
    constexpr uintptr_t kInputOffset = Plan::kInputOffset;
    constexpr uintptr_t kCandidateValueOffset = Plan::kCandidateValueOffset;
    constexpr uintptr_t kCandidateIndexLowOffset = Plan::kCandidateIndexLowOffset;
    constexpr uintptr_t kCandidateIndexHighOffset = Plan::kCandidateIndexHighOffset;
    constexpr uintptr_t kHistogramOffset = Plan::kHistogramOffset;
    constexpr uintptr_t kHighHistogramOffset = Plan::kHighHistogramOffset;
    constexpr uintptr_t kThresholdOffset = Plan::kThresholdOffset;
    constexpr uintptr_t kStateOffset = Plan::kStateOffset;
    constexpr uintptr_t kTemporaryPositionOffset = Plan::kTemporaryPositionOffset;
    constexpr uintptr_t kShufflePageIdOffset = Plan::kShufflePageIdOffset;
    // Only consulted by `ascendc_assert`, which is a no-op outside the device pass.
    [[maybe_unused]] constexpr uint32_t kShufflePageCapacity = Plan::kShufflePageCapacity;
    constexpr uint32_t kSortTemporaryBytes = Plan::kSortTemporaryBytes;
    constexpr uintptr_t kSortedIndexOffset = Plan::kSortedIndexOffset;
    constexpr uintptr_t kSortPermutationOffset = Plan::kSortPermutationOffset;
    constexpr uintptr_t kSortTemporaryOffset = Plan::kSortTemporaryOffset;

    static_assert(std::is_same_v<value_t, bfloat16_t>);
    static_assert(std::is_same_v<output_idx_t, int32_t>);

    auto* ub_topk_value = reinterpret_cast<__ubuf__ value_t*>(kCandidateValueOffset);
    auto* ub_topk_index_low = reinterpret_cast<__ubuf__ uint16_t*>(kCandidateIndexLowOffset);
    auto* ub_topk_index_high = reinterpret_cast<__ubuf__ uint16_t*>(kCandidateIndexHighOffset);
    auto* ub_warmup = reinterpret_cast<__ubuf__ value_t*>(kCandidateValueOffset);
    auto* ub_input = reinterpret_cast<__ubuf__ value_t*>(kInputOffset);
    auto* ub_histogram = reinterpret_cast<__ubuf__ uint16_t*>(kHistogramOffset);
    auto* ub_high_histogram = reinterpret_cast<__ubuf__ uint16_t*>(kHighHistogramOffset);
    auto* ub_threshold = reinterpret_cast<__ubuf__ uint16_t*>(kThresholdOffset);
    auto* ub_result_count = reinterpret_cast<__ubuf__ uint32_t*>(kStateOffset);
    auto* ub_nan_count = reinterpret_cast<__ubuf__ uint32_t*>(kStateOffset + 32);
    auto* ub_temporary_position = reinterpret_cast<__ubuf__ uint16_t*>(kTemporaryPositionOffset);
    auto* ub_shuffle_page_ids = reinterpret_cast<__ubuf__ uint16_t*>(kShufflePageIdOffset);
    auto* ub_output_index = reinterpret_cast<__ubuf__ int32_t*>(ub_input);

    event_t load_events[kNumStages];
    event_t warmup_events[kWarmupPages];
    for (uint32_t stage = 0; stage < kNumStages; ++stage) {
        load_events[stage] = event_t(stage);
        set_flag(PIPE_V, PIPE_MTE2, load_events[stage]);
    }
    for (uint32_t page = 0; page < kWarmupPages; ++page)
        warmup_events[page] = event_t(page);

    if (valid_len <= topk) {
        if (valid_len != 0) {
            wait_flag(PIPE_V, PIPE_MTE2, load_events[0]);
            copy_gm_to_ubuf_align_v2(ub_input, row_in, 0, 1, valid_len * sizeof(value_t), 0, 0,
                                     false,
                                     static_cast<uint8_t>(
                                         LD_L2CacheType::L2_CACHE_HINT_NOTALLOC_CLEAN),
                                     valid_len * sizeof(value_t),
                                     valid_len * sizeof(value_t));
            set_flag(PIPE_MTE2, PIPE_V, load_events[0]);
            wait_flag(PIPE_MTE2, PIPE_V, load_events[0]);
        }
        if constexpr (kCompleteRows) {
            ub_output_index = reinterpret_cast<__ubuf__ int32_t*>(ub_topk_index_low);
            if (return_value)
                topk_prepare_short_row<true>(
                    ub_input, ub_topk_value, ub_output_index, valid_len, topk, value_oob_fill_bits,
                    static_cast<int32_t>(idx_oob_fill), ub_nan_count);
            else
                topk_prepare_short_row<false>(
                    ub_input, ub_topk_value, ub_output_index, valid_len, topk, value_oob_fill_bits,
                    static_cast<int32_t>(idx_oob_fill), ub_nan_count);
        } else {
            check_pool_scores(ub_input, valid_len, ub_nan_count);
        }
        if (valid_len != 0)
            set_flag(PIPE_V, PIPE_MTE2, load_events[0]);
    } else {
        constexpr uint32_t kPagesPerBlock = kBlockSize / kShufflePageSize;
        const uint32_t num_shuffle_pages = ceil_div(valid_len, kShufflePageSize);
        ascendc_assert(num_shuffle_pages <= kShufflePageCapacity, "topk shuffle page map overflow");
        const uint64_t input_hash = ld_dev(reinterpret_cast<__gm__ uint64_t*>(row_in), int16_t(0));
        const uint64_t permutation_seed = input_hash ^ uint64_t(valid_len);
        const TopkPermGenerator<kWarmupPages, kShufflePageSize> permutation{valid_len,
                                                                           permutation_seed};
        const uint32_t warmup_pages =
            num_shuffle_pages < kWarmupPages ? num_shuffle_pages : kWarmupPages;

        uint32_t warmup_elements = 0;
        bool initialize_histogram = true;
        for (uint32_t logical_page_id = 0; logical_page_id < warmup_pages; ++logical_page_id) {
            const TopkPage physical_page = permutation.get_page_id(logical_page_id);
            const uint32_t page_offset = physical_page.start_offset;
            const uint32_t page_count = physical_page.len;
            auto* warmup_destination = ub_warmup + logical_page_id * kShufflePageSize;
            copy_gm_to_ubuf_align_v2(warmup_destination, row_in + page_offset, 0, 1,
                                     page_count * sizeof(value_t), 0, 0, false,
                                     static_cast<uint8_t>(
                                         LD_L2CacheType::L2_CACHE_HINT_NOTALLOC_CLEAN),
                                     page_count * sizeof(value_t),
                                     page_count * sizeof(value_t));
            set_flag(PIPE_MTE2, PIPE_V, warmup_events[logical_page_id]);
            wait_flag(PIPE_MTE2, PIPE_V, warmup_events[logical_page_id]);
            topk_build_high_histogram(
                warmup_destination, page_count, ub_high_histogram, initialize_histogram, topk,
                ub_nan_count);
            ub_shuffle_page_ids[logical_page_id] = static_cast<uint16_t>(page_offset / 128);
            initialize_histogram = false;
            warmup_elements += page_count;
        }

        const uint32_t stable_pages = num_shuffle_pages - warmup_pages;
        const uint32_t stable_blocks = ceil_div(stable_pages, kPagesPerBlock);
        if (stable_blocks == 0)
            topk_select_candidates<Config, true, true, kWarmupElements, true>(
                ub_warmup, nullptr, nullptr, warmup_elements, ub_topk_value, ub_topk_index_low,
                ub_topk_index_high, ub_temporary_position, ub_histogram, ub_high_histogram,
                ub_threshold, topk, ub_nan_count);
        else
            topk_select_candidates<Config, true, true, kWarmupElements>(
                ub_warmup, nullptr, nullptr, warmup_elements, ub_topk_value, ub_topk_index_low,
                ub_topk_index_high, ub_temporary_position, ub_histogram, ub_high_histogram,
                ub_threshold, topk, ub_nan_count);
        ub_result_count[0] = aligned(topk, VST_VLD_ALIGN_ELEMENTS);
        constexpr uint32_t kSafeTrigger = kTopkCapacity + kFilteredCapacity;
        for (uint32_t stable_idx = 0; stable_idx < stable_blocks; ++stable_idx) {
            const uint32_t stage = stable_idx % kNumStages;
            wait_flag(PIPE_V, PIPE_MTE2, load_events[stage]);
            auto* block_destination = ub_input + stage * kBlockSize;
            uint32_t count = 0;
            for (uint32_t page = 0; page < kPagesPerBlock; ++page) {
                const uint32_t logical_page_id = warmup_pages + stable_idx * kPagesPerBlock + page;
                if (logical_page_id >= num_shuffle_pages)
                    break;
                const TopkPage physical_page = permutation.get_page_id(logical_page_id);
                const uint32_t page_offset = physical_page.start_offset;
                const uint32_t page_count = physical_page.len;
                copy_gm_to_ubuf_align_v2(
                    block_destination + page * kShufflePageSize, row_in + page_offset, 0, 1,
                    page_count * sizeof(value_t), 0, 0, false,
                    static_cast<uint8_t>(LD_L2CacheType::L2_CACHE_HINT_NOTALLOC_CLEAN),
                    page_count * sizeof(value_t), page_count * sizeof(value_t));
                const uint32_t virtual_page_id = (stable_idx + 1) * kPagesPerBlock + page;
                ub_shuffle_page_ids[virtual_page_id] = static_cast<uint16_t>(page_offset / 128);
                count += page_count;
            }
            set_flag(PIPE_MTE2, PIPE_V, load_events[stage]);
            wait_flag(PIPE_MTE2, PIPE_V, load_events[stage]);
            // Keep virtual indices block-aligned so one filtered block never crosses
            // a 64K boundary and can share one index-high value.
            const uint32_t index_base = (stable_idx + 1) * kBlockSize;
            const bool finalize = stable_idx + 1 == stable_blocks;
            if (finalize)
                topk_select_candidates<Config, false, false, 0, true>(
                    ub_topk_value, ub_topk_index_low, ub_topk_index_high, topk, ub_topk_value,
                    ub_topk_index_low, ub_topk_index_high, ub_temporary_position, ub_histogram,
                    ub_high_histogram, ub_threshold, topk, ub_nan_count, ub_result_count,
                    kSafeTrigger, ub_input + stage * kBlockSize, count, index_base);
            else
                topk_select_candidates<Config, false>(
                    ub_topk_value, ub_topk_index_low, ub_topk_index_high, topk, ub_topk_value,
                    ub_topk_index_low, ub_topk_index_high, ub_temporary_position, ub_histogram,
                    ub_high_histogram, ub_threshold, topk, ub_nan_count, ub_result_count,
                    kSafeTrigger, ub_input + stage * kBlockSize, count, index_base);
            set_flag(PIPE_V, PIPE_MTE2, load_events[stage]);
        }
    }

    // Reject the row before publishing attention indices or candidate counts.
    // Do not call AscendC printf here: persistent .text-only kernel images have
    // no loaded .bss, so printf overshoots the image before trap() runs.
    set_flag(PIPE_V, PIPE_S, event_t(0));
    wait_flag(PIPE_V, PIPE_S, event_t(0));
    if (ub_nan_count[0] != 0) {
        trap();
    }
    if constexpr (!kCompleteRows) {
        if (valid_len <= topk) {
            for (uint32_t stage = 0; stage < kNumStages; ++stage)
                wait_flag(PIPE_V, PIPE_MTE2, load_events[stage]);
            return;
        }
    }
    const bool restore_index = valid_len > topk;
    const bool sort_index =
        topk > 1 && valid_len > topk && ceil_div(valid_len, kShufflePageSize) > kWarmupPages;
    const output_idx_t output_idx_offset =
        row_output_idx_offset == nullptr ? 0 : row_output_idx_offset[0];
    auto* output_index = reinterpret_cast<__ubuf__ int32_t*>(kInputOffset);
    topk_prepare_index<Config>(
        ub_topk_index_low, ub_topk_index_high, ub_shuffle_page_ids, ub_output_index, output_index,
        topk, min(valid_len, topk), restore_index, output_idx_offset);

    if constexpr (kSortedIndex) {
        if (sort_index && !return_value && output_idx_offset == 0 && kTopkCapacity >= 2048 &&
            aligned(valid_len, 64u) <= kInputOffset / sizeof(uint32_t)) {
            topk_compact_sorted_indices(output_index, topk, valid_len);
        } else if (sort_index) {
            LocalTensor<int32_t> source_index_tensor(TPosition::VECCALC, kInputOffset,
                                                     kTopkCapacity);
            LocalTensor<int32_t> sorted_index_tensor(TPosition::VECCALC, kSortedIndexOffset,
                                                     kTopkCapacity);
            LocalTensor<uint32_t> permutation_tensor(TPosition::VECCALC, kSortPermutationOffset,
                                                     kTopkCapacity);
            LocalTensor<uint8_t> temporary_tensor(TPosition::VECCALC, kSortTemporaryOffset,
                                                  kSortTemporaryBytes);
            if (return_value) {
                AscendC::Sort<int32_t, true, DEFAULT_SORT_CONFIG>(
                    sorted_index_tensor, permutation_tensor, source_index_tensor, temporary_tensor,
                    topk);
            } else {
                static_assert(MAX_VOCAB_SIZE <= (1u << 24));
                static_assert(kSortTemporaryBytes >= 8 * kTopkCapacity);
                static_assert(kSortedIndexOffset + 8 * kTopkCapacity <= kSortTemporaryOffset);
                LocalTensor<float> source_float_tensor(TPosition::VECCALC, kInputOffset,
                                                        kTopkCapacity);
                LocalTensor<float> sorted_float_tensor(TPosition::VECCALC, kSortedIndexOffset,
                                                        2 * kTopkCapacity);
                const uint32_t sort_count = aligned(topk, 32u);
                if (sort_count != topk) {
                    topk_pad_index_sort(output_index + sort_count - 32, topk % 32);
                    AscendC::PipeBarrier<PIPE_V>();
                }
                AscendC::Cast<float, int32_t>(source_float_tensor, source_index_tensor,
                                             AscendC::RoundMode::CAST_NONE, sort_count);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Sort<float, true, kIndexMergeSortConfig>(
                    sorted_float_tensor, source_float_tensor, temporary_tensor, sort_count);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast<int32_t, float>(sorted_index_tensor, sorted_float_tensor,
                                             AscendC::RoundMode::CAST_RINT, topk);
                AscendC::PipeBarrier<PIPE_V>();
            }

            auto* permutation = reinterpret_cast<__ubuf__ uint32_t*>(kSortPermutationOffset);
            auto* sorted_index = reinterpret_cast<__ubuf__ int32_t*>(kSortedIndexOffset);
            auto* sorted_value = reinterpret_cast<__ubuf__ value_t*>(ub_topk_index_high);
            if (return_value) {
                topk_get_sorted_value(sorted_value, ub_topk_value, permutation, topk);
                ub_topk_value = sorted_value;
            }
            output_index = sorted_index;
        }
    }

    event_t store_event = event_t(0);
    set_flag(PIPE_V, PIPE_MTE3, store_event);
    wait_flag(PIPE_V, PIPE_MTE3, store_event);
    if (return_value) {
        copy_ubuf_to_gm_align_v2(
            row_out_value, ub_topk_value, 0, 1, topk * sizeof(value_t),
            static_cast<uint8_t>(ST_L2CacheType::L2_CACHE_HINT_NORMAL_FV),
            topk * sizeof(value_t), topk * sizeof(value_t));
    }
    output_store(row_out_index, output_index, topk);
    set_flag(PIPE_MTE3, PIPE_V, store_event);
    wait_flag(PIPE_MTE3, PIPE_V, store_event);

    for (uint32_t stage = 0; stage < kNumStages; ++stage)
        wait_flag(PIPE_V, PIPE_MTE2, load_events[stage]);
}


}  // namespace topk_select_ascend

// PyPTO attention and candidate-pool writeback.
namespace {
constexpr int kPoolIndicesArg = 2;
enum Argument { kScoresArg, kLengthsArg, kTableArg, kRequestsArg, kAttentionIndicesArg, kModeArg, kActiveArg, kSortedArg, kPageRowsArg };
template <typename T>
__aicore__ inline __gm__ T* tensor_data(__gm__ int64_t* args, int slot) {
    auto tensor = reinterpret_cast<__gm__ Tensor*>(args[slot]);
    return reinterpret_cast<__gm__ T*>(tensor->buffer.addr) + tensor->start_offset;
}

template <typename T>
__aicore__ inline __gm__ T* tensor_row(__gm__ int64_t* args, int slot, int64_t row) {
    auto tensor = reinterpret_cast<__gm__ Tensor*>(args[slot]);
    return tensor_data<T>(args, slot) + row * tensor->strides[0];
}

__aicore__ inline int32_t read_scalar(__gm__ int32_t* address) {
    dcci(address, cache_line_t::SINGLE_CACHE_LINE);
    return *address;
}

#if defined(__DAV_VEC__)
__simd_vf__ inline void map_indices(__ubuf__ uint32_t* indices, __ubuf__ uint32_t* pages,
                                   uint32_t visible, uint32_t page_rows) {
    vector_uint32_t position, page_index, page, offset, physical, invalid, page_mask;
    vector_bool valid;
    auto all = asc_create_mask_b32(PAT_ALL);
    asc_duplicate_scalar(invalid, uint32_t(-1), all);
    asc_duplicate_scalar(page_mask, page_rows - 1, all);
    const int16_t page_shift = page_rows == 64 ? 6 : 7;
    for (uint16_t chunk = 0; chunk < 8; ++chunk) {
        asc_loadalign(position, indices + chunk * 64);
        asc_lt_scalar(valid, position, visible, all);
        asc_shiftright_scalar(page_index, position, page_shift, all);
        vgather2(page, pages, page_index, valid);
        asc_shiftleft_scalar(physical, page, page_shift, all);
        asc_and(offset, position, page_mask, all);
        asc_add(physical, physical, offset, all);
        asc_select(physical, physical, invalid, valid);
        asc_storealign(indices + chunk * 64, physical, all);
    }
}

__aicore__ inline void store_indices(__gm__ int32_t* target, __ubuf__ int32_t* source,
                                    uint32_t count) {
    if (count == 0) return;
    copy_ubuf_to_gm_align_v2(
        target, source, 0, 1, count * sizeof(int32_t),
        static_cast<uint8_t>(ST_L2CacheType::L2_CACHE_HINT_NORMAL_FV),
        count * sizeof(int32_t), count * sizeof(int32_t));
}

template <bool kAttentionOutput>
struct DirectOutputStore {
    __gm__ int64_t* args;
    int64_t row;
    uint32_t visible;
    int32_t request;
    __ubuf__ int32_t* prefetched_table;

    __aicore__ inline void operator()(__gm__ int32_t* target, __ubuf__ int32_t* source,
                                      uint32_t topk) const {
        if constexpr (kAttentionOutput) {
            const uint32_t page_rows = args[kPageRowsArg];
            auto table = reinterpret_cast<__gm__ Tensor*>(args[kTableArg]);
            auto table_row = reinterpret_cast<__ubuf__ int32_t*>(0);
            if (prefetched_table != nullptr) {
                table_row = prefetched_table;
                wait_flag(PIPE_MTE2, PIPE_V, event_t(7));
            } else if (visible > 0) {
                table_row = reinterpret_cast<__ubuf__ int32_t*>(0);
                uint32_t pages = (visible + page_rows - 1) >> (page_rows == 64 ? 6 : 7);
                set_flag(PIPE_V, PIPE_MTE2, event_t(7));
                wait_flag(PIPE_V, PIPE_MTE2, event_t(7));
                copy_gm_to_ubuf_align_v2(
                    table_row, tensor_data<int32_t>(args, kTableArg) + int64_t(request) * table->strides[0],
                    0, 1, pages * sizeof(int32_t), 0, 0, false,
                    static_cast<uint8_t>(LD_L2CacheType::L2_CACHE_HINT_NOTALLOC_CLEAN),
                    pages * sizeof(int32_t), pages * sizeof(int32_t));
                set_flag(PIPE_MTE2, PIPE_V, event_t(7));
                wait_flag(PIPE_MTE2, PIPE_V, event_t(7));
            }
            map_indices(reinterpret_cast<__ubuf__ uint32_t*>(source),
                        reinterpret_cast<__ubuf__ uint32_t*>(table_row), visible, page_rows);
            set_flag(PIPE_V, PIPE_MTE3, event_t(7));
            wait_flag(PIPE_V, PIPE_MTE3, event_t(7));
        }
        store_indices(target, source, topk);
    }
};

template <typename Policy, bool kAttentionOutput, bool kSortedIndex>
static __aicore__ __attribute__((noinline)) void select_rows(__gm__ int64_t* args, uint32_t topk, int64_t active) {
    using namespace topk_select_ascend;
    auto scores_tensor = reinterpret_cast<__gm__ Tensor*>(args[kScoresArg]);
    constexpr int indices_arg = kAttentionOutput ? kAttentionIndicesArg : kPoolIndicesArg;
    auto indices_tensor = reinterpret_cast<__gm__ Tensor*>(args[indices_arg]);
    auto scores = tensor_data<bfloat16_t>(args, kScoresArg);
    auto indices = tensor_data<int32_t>(args, indices_arg);
    const int64_t tokens = scores_tensor->shapes[0];
    const int64_t score_stride = scores_tensor->strides[0];
    const int64_t index_stride = indices_tensor->strides[0];
    const int64_t workers = get_block_num(args);
    const uint64_t saved_ctrl = get_ctrl();
    for (int64_t row = get_block_idx(args); row < tokens; row += workers) {
        int64_t visible = row < active ? read_scalar(tensor_row<int32_t>(args, kLengthsArg, row)) : 0;
        if constexpr (!kAttentionOutput) {
            visible = (visible + 7) / 8;
            // PyPTO owns complete rows and the suffix beyond the ranked prefix.
            if (visible <= 0 || topk == 0) continue;
        }
        int32_t request = -1;
        if constexpr (kAttentionOutput) {
            request = visible > 0 ? read_scalar(tensor_row<int32_t>(args, kRequestsArg, row)) : 0;
        }
        auto row_scores = scores + row * score_stride;
        auto row_indices = indices + row * index_stride;
        AscendC::InitSocState();
        __ubuf__ int32_t* prefetched_table = nullptr;
        if constexpr (kAttentionOutput) {
            using LowerPlan = UnifiedBufferMemoryPlan<typename Policy::LowerConfig, kSortedIndex, bfloat16_t>;
            using UpperPlan = UnifiedBufferMemoryPlan<typename Policy::UpperConfig, kSortedIndex, bfloat16_t>;
            constexpr uintptr_t kTableOffset = LowerPlan::kUbEnd > UpperPlan::kUbEnd
                ? LowerPlan::kUbEnd : UpperPlan::kUbEnd;
            constexpr uint32_t kTableCapacity = (TOPK_UB_LIMIT_BYTES - kTableOffset) / sizeof(int32_t);
            const uint32_t page_rows = args[kPageRowsArg];
            uint32_t pages = (visible + page_rows - 1) >> (page_rows == 64 ? 6 : 7);
            if (pages > 0 && pages <= kTableCapacity) {
                auto table = reinterpret_cast<__gm__ Tensor*>(args[kTableArg]);
                prefetched_table = reinterpret_cast<__ubuf__ int32_t*>(kTableOffset);
                copy_gm_to_ubuf_align_v2(
                    prefetched_table,
                    tensor_data<int32_t>(args, kTableArg) + int64_t(request) * table->strides[0],
                    0, 1, pages * sizeof(int32_t), 0, 0, false,
                    static_cast<uint8_t>(LD_L2CacheType::L2_CACHE_HINT_NOTALLOC_CLEAN),
                    pages * sizeof(int32_t), pages * sizeof(int32_t));
                set_flag(PIPE_MTE2, PIPE_V, event_t(7));
            }
        }
        DirectOutputStore<kAttentionOutput> store{args, row, static_cast<uint32_t>(visible), request, prefetched_table};
        if (visible <= Policy::pivot) {
            topk_select_run<typename Policy::LowerConfig, kSortedIndex, bfloat16_t, int32_t, kAttentionOutput>(
                visible, topk, row_scores, nullptr, row_indices, false, nullptr, -1, 0, store);
        } else {
            topk_select_run<typename Policy::UpperConfig, kSortedIndex, bfloat16_t, int32_t, kAttentionOutput>(
                visible, topk, row_scores, nullptr, row_indices, false, nullptr, -1, 0, store);
        }
        asc_sync();
    }
    set_ctrl(saved_ctrl);
}
#if !defined(PREFILL_FP32_HEAD_SUM)
__simd_vf__ inline void fill_invalid_indices(__ubuf__ uint32_t* dst) {
    vector_uint32_t invalid;
    auto all = asc_create_mask_b32(PAT_ALL);
    asc_duplicate_scalar(invalid, uint32_t(-1), all);
    for (uint16_t chunk = 0; chunk < 8; ++chunk)
        asc_storealign(dst + chunk * 64, invalid, all);
}

__simd_callee__ inline void map_reindex_chunk64(
    vector_uint32_t compact, __ubuf__ uint32_t* pool_ub, __ubuf__ uint32_t* pages_ub,
    __ubuf__ uint32_t* dst, uint32_t compact_len, uint32_t visible, uint32_t page_rows) {
    vector_uint32_t slot_idx, off_in_blk, block_id, logical, page_index, page, offset, physical;
    vector_uint32_t zero32, invalid, mask7, page_mask;
    vector_bool valid_c, valid_l;
    auto all = asc_create_mask_b32(PAT_ALL);
    asc_duplicate_scalar(zero32, uint32_t(0), all);
    asc_duplicate_scalar(invalid, uint32_t(-1), all);
    asc_duplicate_scalar(mask7, uint32_t(7), all);
    asc_duplicate_scalar(page_mask, page_rows - 1, all);
    const int16_t page_shift = page_rows == 64 ? 6 : 7;
    asc_lt_scalar(valid_c, compact, compact_len, all);
    asc_shiftright_scalar(slot_idx, compact, 3, all);
    asc_and(off_in_blk, compact, mask7, all);
    asc_select(slot_idx, slot_idx, zero32, valid_c);
    vgather2(block_id, pool_ub, slot_idx, valid_c);
    asc_shiftleft_scalar(logical, block_id, 3, all);
    asc_add(logical, logical, off_in_blk, all);
    asc_select(logical, logical, invalid, valid_c);
    asc_lt_scalar(valid_l, logical, visible, all);
    asc_shiftright_scalar(page_index, logical, page_shift, all);
    asc_select(page_index, page_index, zero32, valid_l);
    vgather2(page, pages_ub, page_index, valid_l);
    asc_shiftleft_scalar(physical, page, page_shift, all);
    asc_and(offset, logical, page_mask, all);
    asc_add(physical, physical, offset, all);
    asc_select(physical, physical, invalid, valid_l);
    asc_storealign(dst, physical, all);
}

// Single-load in-UB exact stable-order Top-512 radix select + physical index mapping.
// Matches torch.argsort(..., descending=True, stable=True)[:512] bit-exactly (lowest-index tie-breaking)
// and eliminates multi-page GM rereads and merge sort for compact_len <= 16384.
__simd_vf__ inline void vf_reindex_select_and_map(
    __ubuf__ bfloat16_t* scores_ub, __ubuf__ uint32_t* pool_ub, __ubuf__ uint32_t* pages_ub,
    __ubuf__ uint16_t* pos_u16, __ubuf__ uint32_t* out_idx, __ubuf__ uint32_t* scratch_u32,
    uint32_t compact_len, uint32_t visible, uint32_t page_rows) {
    using namespace topk_select_ascend;
    constexpr uint32_t kValuesPerReg = 128;
    constexpr uint32_t kKeepMax = 512;
    const vector_bool mask_u16 = asc_create_mask_b16(PAT_ALL);
    const vector_bool all32 = asc_create_mask_b32(PAT_ALL);
    vector_uint16_t zero16, one16, fin_acc, neg_zero, exp_mask, neg_inf;
    asc_duplicate_scalar(zero16, uint16_t(0), mask_u16);
    asc_duplicate_scalar(one16, uint16_t(1), mask_u16);
    asc_duplicate_scalar(fin_acc, uint16_t(0), mask_u16);
    asc_duplicate_scalar(neg_zero, uint16_t(0x8000), mask_u16);
    asc_duplicate_scalar(exp_mask, uint16_t(0x7f80), mask_u16);
    asc_duplicate_scalar(neg_inf, uint16_t(0xff80), mask_u16);

    // 1. Canonicalize -0.0 -> +0.0, mask non-finite -> -inf, and count finite elements.
    auto* scores_u16 = reinterpret_cast<__ubuf__ uint16_t*>(scores_ub);
    uint32_t remaining = compact_len;
    for (uint32_t off = 0; off < compact_len; off += kValuesPerReg) {
        vector_bool active = asc_update_mask_b16(remaining);
        vector_uint16_t v, exp_bits;
        asc_loadalign(v, scores_u16 + off);
        vector_bool is_nz, is_fin;
        asc_eq(is_nz, v, neg_zero, active);
        asc_select(v, zero16, v, is_nz);
        asc_and(exp_bits, v, exp_mask, mask_u16);
        asc_lt_scalar(is_fin, exp_bits, uint16_t(0x7f80), active);
        asc_select(v, v, neg_inf, is_fin);
        vadd(fin_acc, fin_acc, one16, is_fin, MODE_MERGING);
        asc_storealign(scores_u16 + off, v, mask_u16);
    }
    vector_uint32_t fin_sum_u32;
    asc_reduce_sum(fin_sum_u32, fin_acc, mask_u16);
    asc_storealign(scratch_u32, fin_sum_u32, all32);
    asc_mem_bar(VST_LD);
    asc_mem_bar(VST_VLD);
    const uint32_t finite_count = scratch_u32[0];
    if (finite_count == 0) {
        vector_uint32_t invalid;
        asc_duplicate_scalar(invalid, uint32_t(-1), all32);
        for (uint16_t chunk = 0; chunk < 8; ++chunk)
            asc_storealign(out_idx + chunk * 64, invalid, all32);
        return;
    }

    const uint32_t keep_count = finite_count < kKeepMax ? finite_count : kKeepMax;
    if (finite_count <= kKeepMax) {
        // Keep all finite positions in ascending index order.
        auto* pos_out = pos_u16;
        vector_store_unalign pos_state;
        asc_squeeze_and_storeunalign_init();
        vector_uint16_t position;
        asc_arange(reinterpret_cast<vector_int16_t&>(position), static_cast<int16_t>(0));
        remaining = compact_len;
        for (uint32_t off = 0; off < compact_len; off += kValuesPerReg) {
            vector_bool active = asc_update_mask_b16(remaining);
            vector_uint16_t v, exp_bits;
            asc_loadalign(v, scores_u16 + off);
            asc_and(exp_bits, v, exp_mask, mask_u16);
            vector_bool is_fin;
            asc_lt_scalar(is_fin, exp_bits, uint16_t(0x7f80), active);
            vector_uint16_t packed;
            asc_squeeze_and_storeunalign(pos_out, packed, pos_state, position, is_fin);
            asc_add_scalar(position, position, static_cast<uint16_t>(kValuesPerReg), mask_u16);
        }
        asc_squeeze_and_storeunalign_finalize(pos_out, pos_state);
    } else {
        // 2. Exact 2-pass 256-bin BF16 radix selection in UB (uint16 bins never overflow for <=16384).
        vector_uint16_t hist_low = zero16, hist_high = zero16;
        vector_uint8_t unused_prefix;
        topk_accumulate_histogram<true, true>(hist_low, hist_high, scores_ub, compact_len, unused_prefix);

        vector_uint16_t rank, high_bucket;
        asc_duplicate_scalar(rank, static_cast<uint16_t>(keep_count), mask_u16);
        topk_find_bucket(high_bucket, hist_low, hist_high, rank);

        vector_uint16_t previous_count, lane_mask, scratch, bucket_lane;
        asc_duplicate_scalar(lane_mask, uint16_t(127), mask_u16);
        asc_add_scalar(bucket_lane, high_bucket, uint16_t(-1), mask_u16);
        asc_and(bucket_lane, bucket_lane, lane_mask, mask_u16);
        vector_bool bucket_cond;
        asc_le_scalar(bucket_cond, high_bucket, uint16_t(128), mask_u16);
        asc_select(scratch, hist_low, hist_high, bucket_cond);
        asc_gather(previous_count, scratch, bucket_lane);
        asc_eq_scalar(bucket_cond, high_bucket, uint16_t(0), mask_u16);
        asc_select(previous_count, zero16, previous_count, bucket_cond);
        asc_sub(rank, rank, previous_count, mask_u16);
        asc_duplicate_scalar(scratch, uint16_t(0xff), mask_u16);
        asc_sub(high_bucket, scratch, high_bucket, mask_u16);

        vector_uint8_t high_prefix, unused_hi;
        asc_deintlv(high_prefix, unused_hi, reinterpret_cast<vector_uint8_t&>(high_bucket),
                    reinterpret_cast<vector_uint8_t&>(high_bucket));
        hist_low = zero16;
        hist_high = zero16;
        topk_accumulate_histogram<false>(hist_low, hist_high, scores_ub, compact_len, high_prefix);

        vector_uint16_t low_bucket, threshold_key, high_bucket_count;
        asc_duplicate_highest(high_bucket_count, hist_high, mask_u16);
        asc_sub(rank, high_bucket_count, rank, mask_u16);
        asc_add(rank, rank, one16, mask_u16);
        topk_find_bucket(low_bucket, hist_low, hist_high, rank);

        vector_uint16_t pivot_low_count, greater_count, equal_limit;
        asc_and(bucket_lane, low_bucket, lane_mask, mask_u16);
        asc_lt_scalar(bucket_cond, low_bucket, uint16_t(128), mask_u16);
        asc_select(scratch, hist_low, hist_high, bucket_cond);
        asc_gather(pivot_low_count, scratch, bucket_lane);
        asc_sub(rank, high_bucket_count, pivot_low_count, mask_u16);
        asc_add(greater_count, previous_count, rank, mask_u16);
        asc_duplicate_scalar(rank, static_cast<uint16_t>(keep_count), mask_u16);
        asc_sub(equal_limit, rank, greater_count, mask_u16);

        asc_shiftleft_scalar(threshold_key, high_bucket, int16_t(8), mask_u16);
        asc_or(threshold_key, threshold_key, low_bucket, mask_u16);
        asc_ge_scalar(bucket_cond, high_bucket, uint16_t(0x80), mask_u16);
        asc_duplicate_scalar(lane_mask, uint16_t(0x8000), mask_u16);
        asc_duplicate_scalar(scratch, uint16_t(0xffff), mask_u16);
        asc_select(scratch, lane_mask, scratch, bucket_cond);
        asc_xor(threshold_key, threshold_key, scratch, mask_u16);

        vector_bool threshold_negative;
        asc_lt_scalar(threshold_negative, reinterpret_cast<vector_int16_t&>(threshold_key), int16_t(0), mask_u16);
        vector_uint16_t compare_mask, neg_cmp_mask;
        asc_duplicate_scalar(compare_mask, uint16_t(0), mask_u16);
        asc_duplicate_scalar(neg_cmp_mask, uint16_t(0x7fff), mask_u16);
        asc_select(compare_mask, neg_cmp_mask, compare_mask, threshold_negative);
        vector_uint16_t threshold_compare;
        asc_xor(threshold_compare, threshold_key, compare_mask, mask_u16);

        // 3. Linear 0..compact_len-1 scan: outputs strictly ascending compact indices (zero sort needed).
        vector_uint16_t equal_seen = zero16;
        auto* pos_out = pos_u16;
        vector_store_unalign pos_state;
        asc_squeeze_and_storeunalign_init();
        remaining = compact_len;
        auto* src_ptr = scores_ub;
        vector_uint16_t position;
        asc_arange(reinterpret_cast<vector_int16_t&>(position), static_cast<int16_t>(0));
        for (uint32_t off = 0; off < compact_len; off += kValuesPerReg) {
            vector_bool active = asc_update_mask_b16(remaining);
            vector_bfloat16_t value;
            asc_loadalign_postupdate(value, src_ptr, static_cast<int32_t>(kValuesPerReg));
            vector_uint16_t value_compare;
            asc_xor(value_compare, reinterpret_cast<vector_uint16_t&>(value), compare_mask, active);
            vector_bool greater, equal;
            asc_gt(greater, reinterpret_cast<vector_int16_t&>(value_compare),
                   reinterpret_cast<vector_int16_t&>(threshold_compare), active);
            asc_eq(equal, reinterpret_cast<vector_int16_t&>(value_compare),
                   reinterpret_cast<vector_int16_t&>(threshold_compare), active);
            vector_uint16_t equal_prefix = zero16;
            asc_unsqueeze(equal_prefix, equal);
            vadd(equal_prefix, equal_prefix, one16, equal, MODE_MERGING);
            asc_add(equal_prefix, equal_prefix, equal_seen, mask_u16);
            vector_bool take_equal, selected;
            asc_ge(take_equal, equal_limit, equal_prefix, equal);
            asc_or(selected, greater, take_equal, active);
            vector_uint16_t packed;
            asc_squeeze_and_storeunalign(pos_out, packed, pos_state, position, selected);
            asc_duplicate_highest(equal_seen, equal_prefix, mask_u16);
            asc_add_scalar(position, position, static_cast<uint16_t>(kValuesPerReg), mask_u16);
        }
        asc_squeeze_and_storeunalign_finalize(pos_out, pos_state);
    }
    asc_mem_bar(VST_VLD);

    // 4. Unpack uint16 -> uint32 and map compact -> logical -> physical cache row in place.
    vector_uint16_t inv16;
    asc_duplicate_scalar(inv16, uint16_t(0xffff), mask_u16);
    uint32_t keep_rem = keep_count;
    for (uint32_t c = 0; c < 4; ++c) {
        vector_bool keep_mask = asc_update_mask_b16(keep_rem);
        vector_uint16_t p16, lo16, hi16;
        asc_loadalign(p16, pos_u16 + c * 128);
        asc_select(p16, p16, inv16, keep_mask);
        asc_intlv(lo16, hi16, p16, zero16);
        map_reindex_chunk64(reinterpret_cast<vector_uint32_t&>(lo16), pool_ub, pages_ub,
                            out_idx + c * 128, compact_len, visible, page_rows);
        map_reindex_chunk64(reinterpret_cast<vector_uint32_t&>(hi16), pool_ub, pages_ub,
                            out_idx + c * 128 + 64, compact_len, visible, page_rows);
    }
}

static __aicore__ __attribute__((noinline)) void select_reindex_rows(__gm__ int64_t* args) {
    using namespace topk_select_ascend;
    auto scores_tensor = reinterpret_cast<__gm__ Tensor*>(args[0]);
    auto table_tensor = reinterpret_cast<__gm__ Tensor*>(args[2]);
    auto pool_tensor = reinterpret_cast<__gm__ Tensor*>(args[4]);
    auto indices_tensor = reinterpret_cast<__gm__ Tensor*>(args[6]);
    auto scores = tensor_data<bfloat16_t>(args, 0);
    auto table = tensor_data<int32_t>(args, 2);
    auto pool_ids = tensor_data<int32_t>(args, 4);
    auto indices = tensor_data<int32_t>(args, 6);
    const int64_t tokens = scores_tensor->shapes[0];
    const int64_t score_stride = scores_tensor->strides[0];
    const int64_t table_rows = table_tensor->shapes[0];
    const uint32_t table_cols = static_cast<uint32_t>(table_tensor->shapes[1]);
    const int64_t table_stride = table_tensor->strides[0];
    const int64_t pool_stride = pool_tensor->strides[0];
    const int64_t pool_cap = pool_tensor->shapes[1];
    const int64_t index_stride = indices_tensor->strides[0];
    const int64_t active = args[8];
    const uint32_t page_rows = static_cast<uint32_t>(args[9]);
    const uint32_t page_shift = page_rows == 64 ? 6u : 7u;
    const int64_t workers = get_block_num(args);
    const uint64_t saved_ctrl = get_ctrl();
    for (int64_t row = get_block_idx(args); row < tokens; row += workers) {
        int32_t visible = row < active ? read_scalar(tensor_row<int32_t>(args, 1, row)) : 0;
        int32_t request = (row < active && visible > 0) ? read_scalar(tensor_row<int32_t>(args, 3, row)) : -1;
        const bool req_ok = request >= 0 && request < table_rows && table_cols > 0;
        int32_t pcnt = (row < active && visible > 0 && req_ok) ? read_scalar(tensor_row<int32_t>(args, 5, row)) : 0;
        uint32_t count = pcnt > 0 ? static_cast<uint32_t>(pcnt < pool_cap ? pcnt : pool_cap) : 0u;
        uint32_t compact_len = 0;
        if (count > 0 && visible > 0 && req_ok) {
            uint32_t max_table_blks = table_cols * (page_rows / 8u);
            uint32_t avail_blks = static_cast<uint32_t>(visible + 7) / 8u;
            if (avail_blks > max_table_blks) avail_blks = max_table_blks;
            if (count > avail_blks) count = avail_blks;
            __gm__ int32_t* row_pool = pool_ids + row * pool_stride;
            while (count > 0) {
                int32_t b = read_scalar(row_pool + count - 1);
                if (b >= 0 && static_cast<uint32_t>(b) < avail_blks) {
                    uint32_t rem = static_cast<uint32_t>(visible) - static_cast<uint32_t>(b) * 8u;
                    compact_len = (count - 1u) * 8u + (rem < 8u ? rem : 8u);
                    break;
                }
                --count;
            }
        }
        auto row_indices = indices + row * index_stride;
        AscendC::InitSocState();
        if (compact_len == 0) {
            auto ub_inv = reinterpret_cast<__ubuf__ uint32_t*>(0);
            fill_invalid_indices(ub_inv);
            set_flag(PIPE_V, PIPE_MTE3, event_t(0));
            wait_flag(PIPE_V, PIPE_MTE3, event_t(0));
            store_indices(row_indices, reinterpret_cast<__ubuf__ int32_t*>(ub_inv), 512);
            asc_sync();
            continue;
        }
        auto scores_ub = reinterpret_cast<__ubuf__ bfloat16_t*>(0);
        auto pool_ub = reinterpret_cast<__ubuf__ int32_t*>(32768);
        auto pos_u16_ub = reinterpret_cast<__ubuf__ uint16_t*>(40960);
        auto out_idx_ub = reinterpret_cast<__ubuf__ uint32_t*>(43008);
        auto scratch_u32_ub = reinterpret_cast<__ubuf__ uint32_t*>(45056);
        auto table_ub = reinterpret_cast<__ubuf__ int32_t*>(49152);
        uint32_t pages = (static_cast<uint32_t>(visible) + page_rows - 1u) >> page_shift;
        if (pages > table_cols) pages = table_cols;
        copy_gm_to_ubuf_align_v2(
            scores_ub, scores + row * score_stride,
            0, 1, compact_len * sizeof(bfloat16_t), 0, 0, false,
            static_cast<uint8_t>(LD_L2CacheType::L2_CACHE_HINT_NOTALLOC_CLEAN),
            compact_len * sizeof(bfloat16_t), compact_len * sizeof(bfloat16_t));
        copy_gm_to_ubuf_align_v2(
            pool_ub, pool_ids + row * pool_stride,
            0, 1, count * sizeof(int32_t), 0, 0, false,
            static_cast<uint8_t>(LD_L2CacheType::L2_CACHE_HINT_NOTALLOC_CLEAN),
            count * sizeof(int32_t), count * sizeof(int32_t));
        copy_gm_to_ubuf_align_v2(
            table_ub, table + int64_t(request) * table_stride,
            0, 1, pages * sizeof(int32_t), 0, 0, false,
            static_cast<uint8_t>(LD_L2CacheType::L2_CACHE_HINT_NOTALLOC_CLEAN),
            pages * sizeof(int32_t), pages * sizeof(int32_t));
        set_flag(PIPE_MTE2, PIPE_V, event_t(0));
        wait_flag(PIPE_MTE2, PIPE_V, event_t(0));
        vf_reindex_select_and_map(
            scores_ub, reinterpret_cast<__ubuf__ uint32_t*>(pool_ub),
            reinterpret_cast<__ubuf__ uint32_t*>(table_ub),
            pos_u16_ub, out_idx_ub, scratch_u32_ub,
            compact_len, static_cast<uint32_t>(visible), page_rows);
        set_flag(PIPE_V, PIPE_MTE3, event_t(0));
        wait_flag(PIPE_V, PIPE_MTE3, event_t(0));
        store_indices(row_indices, reinterpret_cast<__ubuf__ int32_t*>(out_idx_ub), 512);
        asc_sync();
    }
    set_ctrl(saved_ctrl);
}

// Pure-AIV in-UB SIMD pool filter for sparse reindex planning: compacts valid
// block IDs whose physical page is mapped into clean_ub and writes count to count_ub[0].
template <uint32_t kBlocksShift>
__simd_vf__ inline void vf_filter_reindex_pool_row(
    __ubuf__ uint32_t* pool_ub, __ubuf__ uint32_t* table_ub,
    __ubuf__ uint32_t* clean_ub, __ubuf__ uint32_t* count_ub,
    uint32_t raw_count, uint32_t avail_blks, uint32_t num_pages
) {
    const vector_bool all32 = asc_create_mask_b32(PAT_ALL);
    vector_uint32_t zero32, one32, cnt_acc;
    asc_duplicate_scalar(zero32, uint32_t(0), all32);
    asc_duplicate_scalar(one32, uint32_t(1), all32);
    asc_duplicate_scalar(cnt_acc, uint32_t(0), all32);

    vector_store_unalign store_state;
    asc_squeeze_and_storeunalign_init();
    uint32_t remaining = raw_count;
    for (uint32_t off = 0; off < raw_count; off += 64) {
        vector_bool active = asc_update_mask_b32(remaining);
        vector_uint32_t b_u32;
        asc_loadalign(b_u32, pool_ub + off);
        // Negative int32 entries wrap to >= 0x80000000u and fail unsigned `<`.
        vector_bool valid_b;
        asc_lt_scalar(valid_b, b_u32, avail_blks, active);
        vector_uint32_t page_idx;
        asc_shiftright_scalar(page_idx, b_u32, kBlocksShift, all32);
        asc_select(page_idx, page_idx, zero32, valid_b);
        vector_uint32_t phys_page;
        vgather2(phys_page, table_ub, page_idx, valid_b);
        vector_bool ok;
        asc_lt_scalar(ok, phys_page, num_pages, valid_b);
        vector_uint32_t packed, add_one;
        asc_squeeze_and_storeunalign(clean_ub, packed, store_state, b_u32, ok);
        asc_select(add_one, one32, zero32, ok);
        asc_add(cnt_acc, cnt_acc, add_one, all32);
    }
    asc_squeeze_and_storeunalign_finalize(clean_ub, store_state);
    vector_uint32_t sum_u32;
    asc_reduce_sum(sum_u32, cnt_acc, all32);
    asc_storealign(count_ub, sum_u32, all32);
    asc_mem_bar(VST_LD);
}

static __aicore__ inline uint32_t align_q_block_begin_bypass(
    __gm__ int32_t* request_indices, uint32_t query_idx, uint32_t num_q_tokens
) {
    if (query_idx >= num_q_tokens)
        return num_q_tokens;
    const int32_t request_idx = asc_load_dev(request_indices + query_idx);
    if (request_idx < 0)
        return query_idx;
    uint32_t request_begin = query_idx;
    while (request_begin && asc_load_dev(request_indices + request_begin - 1) == request_idx)
        --request_begin;
    while (query_idx < num_q_tokens && asc_load_dev(request_indices + query_idx) == request_idx &&
           (query_idx - request_begin) % deep_gemm::layout::sparse_mqa::kBlockQ)
        ++query_idx;
    return query_idx;
}

static __aicore__ __attribute__((noinline)) void run_reindex_plan(__gm__ int64_t* args) {
    using namespace deep_gemm::layout::paged_sparse_mqa_logits;
    constexpr uint32_t kNumAICores = 32;
    constexpr uint32_t kRowCapacity = kMaxOutputTokens / 8;  // 2048
    constexpr uint32_t kTableUbCap = 225280u / sizeof(uint32_t);  // 56320 pages (220 KiB)
    const uint64_t saved_ctrl = get_ctrl();
    asc_init();
    const uint32_t worker = get_block_idx(args);
    const uint32_t workers = get_block_num(args);
    auto pool_t = reinterpret_cast<__gm__ Tensor*>(args[0]);
    const int64_t active_i64 = args[10];
    const uint32_t max_tokens = static_cast<uint32_t>(pool_t->shapes[0]);
    const uint32_t num_q_tokens = active_i64 > 0 ? min(static_cast<uint32_t>(active_i64), max_tokens) : 0u;
    auto range_costs = reinterpret_cast<__gm__ uint64_t*>(tensor_data<int64_t>(args, 9));
    if (num_q_tokens == 0) {
        if (worker == 0) {
            for (uint32_t i = 0; i < 2 * kNumAICores; ++i)
                asc_store_dev(range_costs + i, uint64_t{0});
        }
        asc_sync_pipe(PIPE_ALL);
        asc_sync();
        set_ctrl(saved_ctrl);
        return;
    }
    auto table_t = reinterpret_cast<__gm__ Tensor*>(args[4]);
    auto key_t = reinterpret_cast<__gm__ Tensor*>(args[5]);
    auto clean_t = reinterpret_cast<__gm__ Tensor*>(args[6]);
    const uint32_t pool_stride = static_cast<uint32_t>(pool_t->strides[0]);
    const uint32_t pool_cap = static_cast<uint32_t>(pool_t->shapes[1]);
    const uint64_t table_stride = static_cast<uint64_t>(table_t->strides[0]);
    const int32_t table_rows = static_cast<int32_t>(table_t->shapes[0]);
    const uint32_t table_cols = static_cast<uint32_t>(table_t->shapes[1]);
    const uint32_t num_pages = static_cast<uint32_t>(key_t->shapes[0]);
    const uint32_t page_rows = static_cast<uint32_t>(key_t->shapes[1]);
    const uint32_t page_shift = page_rows == 64 ? 6u : 7u;
    const uint32_t blocks_shift = page_rows == 64 ? 3u : 4u;
    const uint32_t blocks_per_page = page_rows >> 3;
    const uint32_t clean_stride = static_cast<uint32_t>(clean_t->strides[0]);
    auto pool_ids = tensor_data<int32_t>(args, 0);
    auto pool_counts = tensor_data<int32_t>(args, 1);
    auto lengths = tensor_data<int32_t>(args, 2);
    auto req_ids = tensor_data<int32_t>(args, 3);
    auto block_table = tensor_data<int32_t>(args, 4);
    auto clean_pool_ids = tensor_data<int32_t>(args, 6);
    auto clean_pool_counts = tensor_data<int32_t>(args, 7);
    auto q_block_stats = reinterpret_cast<__gm__ QBlockStats*>(tensor_data<int32_t>(args, 8));

    // Full AIV UB layout (237 KiB <= 248 KiB):
    //   [0..8192)       : pool_ub  (2048 x uint32)
    //   [8192..16896)   : clean_ub (2176 x uint32, 128-elem squeeze headroom)
    //   [16896..17152)  : count_ub (64 x uint32 = 256 B)
    //   [17408..242688) : table_ub (56320 x uint32 = 220 KiB)
    auto pool_ub = reinterpret_cast<__ubuf__ uint32_t*>(0);
    auto clean_ub = reinterpret_cast<__ubuf__ uint32_t*>(8192);
    auto count_ub = reinterpret_cast<__ubuf__ uint32_t*>(16896);
    auto table_ub = reinterpret_cast<__ubuf__ uint32_t*>(17408);

    for (uint32_t aiv_idx = worker; aiv_idx < 2 * kNumAICores; aiv_idx += workers) {
        const uint32_t first = (aiv_idx * num_q_tokens + 2 * kNumAICores - 1) / (2 * kNumAICores);
        const uint32_t end = ((aiv_idx + 1) * num_q_tokens + 2 * kNumAICores - 1) / (2 * kNumAICores);
        uint32_t q = first < end ? align_q_block_begin_bypass(req_ids, first, num_q_tokens) : first;
        uint64_t total_cost = 0;
        while (q < end) {
            const int32_t req = asc_load_dev(req_ids + q);
            uint32_t num_q_block_queries = 1;
            if (req >= 0) {
                while (num_q_block_queries < kBlockQ && q + num_q_block_queries < num_q_tokens &&
                       asc_load_dev(req_ids + q + num_q_block_queries) == req)
                    ++num_q_block_queries;
            }
            int32_t klen_arr[kBlockQ] = {};
            int32_t pcnt_arr[kBlockQ] = {};
            uint32_t max_klen = 0;
            for (uint32_t q_off = 0; q_off < num_q_block_queries; ++q_off) {
                const uint32_t row_idx = q + q_off;
                klen_arr[q_off] = asc_load_dev(lengths + row_idx);
                pcnt_arr[q_off] = asc_load_dev(pool_counts + row_idx);
                if (klen_arr[q_off] > 0 && static_cast<uint32_t>(klen_arr[q_off]) > max_klen)
                    max_klen = static_cast<uint32_t>(klen_arr[q_off]);
            }
            const bool req_valid = req >= 0 && req < table_rows && table_cols > 0 && num_pages > 0;
            __gm__ int32_t* bt_row = req_valid ? (block_table + static_cast<uint64_t>(req) * table_stride) : nullptr;
            uint32_t max_pages = max_klen > 0 ? ((max_klen + page_rows - 1u) >> page_shift) : 0u;
            if (max_pages > table_cols)
                max_pages = table_cols;
            const bool use_simd_table = req_valid && max_pages > 0 && max_pages <= kTableUbCap;
            if (use_simd_table) {
                asc_copy_gm2ub_align(
                    table_ub, reinterpret_cast<__gm__ uint32_t*>(bt_row),
                    1, max_pages * sizeof(uint32_t), 0, 0, false,
                    asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
                    max_pages * sizeof(uint32_t), max_pages * sizeof(uint32_t));
            }
            uint32_t num_blocks[kBlockQ] = {}, num_total_blocks = 0, num_max_blocks = 0;
            for (uint32_t q_off = 0; q_off < num_q_block_queries; ++q_off) {
                const uint32_t row_idx = q + q_off;
                const int32_t klen = klen_arr[q_off];
                const int32_t pcnt = pcnt_arr[q_off];
                uint32_t written = 0;
                if (req_valid && klen > 0 && pcnt > 0) {
                    const uint32_t raw_count = min(min(pool_cap, kRowCapacity), static_cast<uint32_t>(pcnt));
                    const uint32_t avail_blks = min(
                        static_cast<uint32_t>(klen + 7) / 8u,
                        table_cols * blocks_per_page);
                    if (raw_count > 0 && avail_blks > 0) {
                        __gm__ int32_t* src_row = pool_ids + static_cast<uint64_t>(row_idx) * pool_stride;
                        __gm__ int32_t* dst_row = clean_pool_ids + static_cast<uint64_t>(row_idx) * clean_stride;
                        if (use_simd_table) {
                            asc_copy_gm2ub_align(
                                pool_ub, reinterpret_cast<__gm__ uint32_t*>(src_row),
                                1, raw_count * sizeof(uint32_t), 0, 0, false,
                                asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
                                raw_count * sizeof(uint32_t), raw_count * sizeof(uint32_t));
                            asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
                            asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
                            if (page_rows == 64) {
                                vf_filter_reindex_pool_row<3>(
                                    pool_ub, table_ub, clean_ub, count_ub, raw_count, avail_blks, num_pages);
                            } else {
                                vf_filter_reindex_pool_row<4>(
                                    pool_ub, table_ub, clean_ub, count_ub, raw_count, avail_blks, num_pages);
                            }
                            asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
                            asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
                            asc_ub_dcci_single(count_ub);
                            written = *reinterpret_cast<__ubuf__ volatile uint32_t*>(count_ub);
                            if (written > 0) {
                                asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
                                asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
                                asc_copy_ub2gm_align(
                                    reinterpret_cast<__gm__ uint32_t*>(dst_row), clean_ub,
                                    1, written * sizeof(uint32_t),
                                    asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                                    written * sizeof(uint32_t), written * sizeof(uint32_t));
                                asc_sync_notify(PIPE_MTE3, PIPE_V, EVENT_ID0);
                                asc_sync_wait(PIPE_MTE3, PIPE_V, EVENT_ID0);
                            }
                        } else {
                            for (uint32_t slot = 0; slot < raw_count; ++slot) {
                                const int32_t b = asc_load_dev(src_row + slot);
                                if (b >= 0 && static_cast<uint32_t>(b) < avail_blks) {
                                    const uint32_t page_idx = static_cast<uint32_t>(b) >> blocks_shift;
                                    const int32_t phys_page = asc_load_dev(bt_row + page_idx);
                                    if (phys_page >= 0 && static_cast<uint32_t>(phys_page) < num_pages)
                                        asc_store_dev(dst_row + written++, b);
                                }
                            }
                        }
                    }
                }
                asc_store_dev(clean_pool_counts + row_idx, static_cast<int32_t>(written));
                num_blocks[q_off] = written;
                num_total_blocks += written;
                num_max_blocks = max(num_max_blocks, written);
            }
            const uint32_t q_block_cost = num_total_blocks
                ? (num_max_blocks + num_total_blocks) * 8u + 4096u * num_q_block_queries : 0u;
            auto stats = q_block_stats + q;
            asc_store_dev(&stats->num_q_block_queries, num_q_block_queries);
            asc_store_dev(&stats->cost, q_block_cost);
            asc_store_dev(&stats->packed_block_counts[0], num_blocks[0] | (num_blocks[1] << 16));
            asc_store_dev(&stats->packed_block_counts[1], num_blocks[2] | (num_blocks[3] << 16));
            total_cost += q_block_cost;
            q += num_q_block_queries;
        }
        asc_store_dev(range_costs + aiv_idx, total_cost);
    }
    asc_sync_pipe(PIPE_ALL);
    asc_sync();
    set_ctrl(saved_ctrl);
}
#endif  // !PREFILL_FP32_HEAD_SUM
#endif
}  // namespace

#endif  // __DAV_VEC__

// SIMT headers introduce math overloads for SIMT lanes. Keep them local
// to the metadata section, after the scalar/SIMD scoring and TopK code.
#if defined(__DAV_VEC__)
#include <simt_api/asc_simt.h>

namespace deep_gemm {

template <typename T>
__simt_callee__ __aicore__ inline T warp_prefix_sum(T value, uint32_t lane_idx) {
    constexpr uint32_t kWarpSize = 32;
    for (uint32_t delta = 1; delta < kWarpSize; delta <<= 1) {
        const T previous = asc_shfl_up(value, delta);
        if (lane_idx >= delta)
            value += previous;
    }
    return value;
}

// Each input is strictly increasing; equal endpoints advance together across inputs.
template <uint32_t kNumInputs>
__simt_callee__ __aicore__ inline uint32_t sorted_union_partition(
    __ubuf__ volatile uint32_t** ub_inputs, const uint32_t* num_items, uint32_t thread_idx,
    uint32_t num_threads, uint32_t* input_begins, uint32_t& num_input_items) {
    constexpr uint32_t kNoKey = 0xffffffffu;
    uint32_t num_active_inputs = 0;
    num_input_items = 0;
    #pragma unroll
    for (uint32_t input_idx = 0; input_idx < kNumInputs; ++input_idx) {
        input_begins[input_idx] = 0;
        num_input_items += num_items[input_idx];
        num_active_inputs += num_items[input_idx] != 0;
    }
    uint32_t partition_begin = thread_idx * num_input_items / num_threads;
    int32_t num_remaining = partition_begin;
    #pragma unroll
    for (uint32_t input_idx = 0; input_idx < kNumInputs; ++input_idx) {
        const uint32_t num_other_items = num_input_items - num_items[input_idx];
        input_begins[input_idx] = max(partition_begin, num_other_items) - num_other_items;
        num_remaining -= input_begins[input_idx];
    }
    const uint32_t shift = (num_active_inputs >= 2) + (num_active_inputs >= 3);
    while (num_remaining > 0) {
        const uint32_t step = max(static_cast<uint32_t>(num_remaining) >> shift, 1u);
        uint32_t keys[kNumInputs], num_steps[kNumInputs], min_key = kNoKey;
        #pragma unroll
        for (uint32_t input_idx = 0; input_idx < kNumInputs; ++input_idx) {
            num_steps[input_idx] = min(step, num_items[input_idx] - input_begins[input_idx]);
            keys[input_idx] = num_steps[input_idx] ? ub_inputs[input_idx][input_begins[input_idx] + num_steps[input_idx] - 1] : kNoKey;
            min_key = min(min_key, keys[input_idx]);
        }
        #pragma unroll
        for (uint32_t input_idx = 0; input_idx < kNumInputs; ++input_idx) {
            const uint32_t num_advanced = keys[input_idx] == min_key ? num_steps[input_idx] : 0;
            input_begins[input_idx] += num_advanced;
            num_remaining -= num_advanced;
        }
    }
    return partition_begin - num_remaining;
}

template <uint32_t kNumInputs>
__simt_callee__ __aicore__ inline uint32_t sorted_union_advance(
    __ubuf__ volatile uint32_t** ub_inputs, const uint32_t* num_items, uint32_t* input_positions,
    uint32_t* item_positions, uint32_t& key) {
    constexpr uint32_t kNoKey = 0xffffffffu;
    uint32_t keys[kNumInputs];
    key = kNoKey;
    #pragma unroll
    for (uint32_t input_idx = 0; input_idx < kNumInputs; ++input_idx) {
        keys[input_idx] = input_positions[input_idx] < num_items[input_idx] ? ub_inputs[input_idx][input_positions[input_idx]] : kNoKey;
        key = min(key, keys[input_idx]);
    }
    uint32_t input_mask = 0;
    #pragma unroll
    for (uint32_t input_idx = 0; input_idx < kNumInputs; ++input_idx) {
        item_positions[input_idx] = input_positions[input_idx];
        const bool advance = keys[input_idx] == key;
        input_mask |= static_cast<uint32_t>(advance) << input_idx;
        input_positions[input_idx] += advance;
    }
    return input_mask;
}

} // namespace deep_gemm
#endif

#if defined(__DAV_VEC__)
// DeepGEMM-Ascend: paged_mqa_logits_metadata.hpp
namespace deep_gemm {

// The scalar scorer and SIMT threads require separate callable helpers.
__simt_callee__ __aicore__ inline uint32_t simt_ceil_div(uint32_t n, uint32_t d) {
    return (n + d - 1) / d;
}

// Read the current producer values when the persistent AIV reuses a GM address.
__simt_callee__ __aicore__ inline uint32_t load_metadata_input(__gm__ uint32_t* address) {
    return __ldg<LD_L2CacheType::L2_CACHE_HINT_NORMAL_FV, L1CacheType::NON_CACHEABLE>(address);
}

__simt_callee__ __aicore__ inline uint32_t simt_context_len(uint32_t q, uint32_t count, __gm__ uint32_t* lengths) {
    uint32_t context_len = 0;
    for (uint32_t row = q; row < q + count; ++row)
        context_len = max(context_len, load_metadata_input(lengths + row));
    return context_len;
}

inline constexpr uint32_t kNumPagedMQAMetadataThreads = 128;
inline constexpr uint32_t kPagedMQAWarpSize = 32;
inline constexpr uint32_t kNumPagedMQAMetadataWarps = kNumPagedMQAMetadataThreads / kPagedMQAWarpSize;

template <uint32_t kSplitKV, uint32_t kNumQTokensPerTile>
__simt_callee__ __aicore__ inline uint32_t paged_mqa_split_cost(uint32_t num_q_tokens, uint32_t num_kv_tokens) {
    const uint32_t num_q_tiles = simt_ceil_div(num_q_tokens, kNumQTokensPerTile);
    // Measured H8/H16/H32 model: fixed per-split cost plus per-tile cost; H64 uses the tile count.
    const uint32_t cost = kNumQTokensPerTile > 1 ? 2 + 2 * num_q_tiles : num_q_tiles;
    return simt_ceil_div(num_kv_tokens, kSplitKV / 4) * cost + 2;
}

template <uint32_t kSplitKV, uint32_t kNumQTokensPerTile>
__simt_callee__ __aicore__ inline uint32_t paged_mqa_request_cost(uint32_t q_token_start, uint32_t num_q_tokens,
                                                                  __gm__ uint32_t* context_lens) {
    const uint32_t context_len = simt_context_len(q_token_start, num_q_tokens, context_lens);
    const uint32_t num_kv_splits = simt_ceil_div(context_len, kSplitKV);
    if (num_kv_splits == 0)
        return 0;
    const uint32_t full_split_cost = paged_mqa_split_cost<kSplitKV, kNumQTokensPerTile>(num_q_tokens, kSplitKV);
    const uint32_t last_tokens = context_len - (num_kv_splits - 1) * kSplitKV;
    return (num_kv_splits - 1) * full_split_cost +
           paged_mqa_split_cost<kSplitKV, kNumQTokensPerTile>(num_q_tokens, last_tokens);
}

__simt_callee__ __aicore__ inline uint32_t paged_mqa_thread_exclusive_sum(uint32_t value, uint32_t lane_idx,
                                                                          uint32_t warp_idx,
                                                                          __ubuf__ uint32_t* warp_sums) {
    const uint32_t lane_prefix = warp_prefix_sum(value, lane_idx);
    if (lane_idx == kPagedMQAWarpSize - 1)
        warp_sums[warp_idx] = lane_prefix;
    asc_syncthreads();

    if (warp_idx == 0) {
        value = lane_idx < kNumPagedMQAMetadataWarps ? warp_sums[lane_idx] : 0;
        value = warp_prefix_sum(value, lane_idx);
        if (lane_idx < kNumPagedMQAMetadataWarps)
            warp_sums[lane_idx] = value;
    }
    asc_syncthreads();

    const uint32_t warp_offset = warp_idx == 0 ? 0 : warp_sums[warp_idx - 1];
    const uint32_t previous_prefix = asc_shfl_up(lane_prefix, 1);
    return warp_offset + (lane_idx == 0 ? 0 : previous_prefix);
}

__simt_callee__ __aicore__ inline void paged_mqa_prefix_scan(uint32_t num_items, __ubuf__ uint32_t* prefix,
                                                             __ubuf__ uint32_t* warp_sums) {
    const uint32_t thread_idx = threadIdx.x;
    const uint32_t lane_idx = thread_idx % kPagedMQAWarpSize;
    const uint32_t warp_idx = thread_idx / kPagedMQAWarpSize;
    // Keep adjacent threads' chunks on different UB banks by using an odd lane stride.
    const uint32_t num_items_per_thread = simt_ceil_div(num_items, kNumPagedMQAMetadataThreads) | 1u;
    const uint32_t item_begin_idx = min(thread_idx * num_items_per_thread, num_items);
    const uint32_t item_end_idx = min(item_begin_idx + num_items_per_thread, num_items);

    uint32_t thread_sum = 0;
    for (uint32_t item_idx = item_begin_idx; item_idx < item_end_idx; ++item_idx) {
        thread_sum += prefix[item_idx];
        prefix[item_idx] = thread_sum;
    }

    const uint32_t thread_offset = paged_mqa_thread_exclusive_sum(thread_sum, lane_idx, warp_idx, warp_sums);
    for (uint32_t item_idx = item_begin_idx; item_idx < item_end_idx; ++item_idx)
        prefix[item_idx] += thread_offset;
    asc_syncthreads();
}

template <uint32_t kSplitKV, uint32_t kNumQTokensPerTile, uint32_t kNumCores>
__simt_vf__ __aicore__ __launch_bounds__(kNumPagedMQAMetadataThreads) inline void paged_mqa_logits_metadata_vf(
    uint32_t num_q_tokens,
    __gm__ uint32_t* context_lens, __gm__ uint32_t* indices,
    __ubuf__ uint32_t* metadata_ub,
    __ubuf__ uint32_t* prefix, __ubuf__ uint16_t* request_starts,
    __ubuf__ uint32_t* warp_sums
) {
    const uint32_t thread_idx = threadIdx.x;
    const uint32_t lane_idx = thread_idx % kPagedMQAWarpSize;
    const uint32_t warp_idx = thread_idx / kPagedMQAWarpSize;
    const uint32_t metadata_idx = thread_idx * 2;
    if (thread_idx <= kNumCores) {
        metadata_ub[metadata_idx] = num_q_tokens;
        metadata_ub[metadata_idx + 1] = 0;
    }

    const uint32_t num_q_tokens_per_thread = simt_ceil_div(num_q_tokens, kNumPagedMQAMetadataThreads);
    const uint32_t q_token_begin_idx = min(thread_idx * num_q_tokens_per_thread, num_q_tokens);
    const uint32_t q_token_end_idx = min(q_token_begin_idx + num_q_tokens_per_thread, num_q_tokens);
    uint32_t num_request_starts = 0;
    for (uint32_t q_token_idx = q_token_begin_idx; q_token_idx < q_token_end_idx; ++q_token_idx) {
        const bool is_request_start = q_token_idx == 0 ||
            load_metadata_input(indices + q_token_idx) != load_metadata_input(indices + q_token_idx - 1);
        prefix[q_token_idx] = is_request_start;
        num_request_starts += is_request_start;
    }
    uint32_t request_idx = paged_mqa_thread_exclusive_sum(num_request_starts, lane_idx, warp_idx, warp_sums);
    const uint32_t num_requests = warp_sums[kNumPagedMQAMetadataWarps - 1];
    for (uint32_t q_token_idx = q_token_begin_idx; q_token_idx < q_token_end_idx; ++q_token_idx) {
        if (prefix[q_token_idx])
            request_starts[request_idx++] = static_cast<uint16_t>(q_token_idx);
    }
    asc_syncthreads();
    for (uint32_t request_idx = thread_idx; request_idx < num_requests; request_idx += kNumPagedMQAMetadataThreads) {
        const uint32_t q_token_start = request_starts[request_idx];
        const uint32_t q_token_end = request_idx + 1 < num_requests ? request_starts[request_idx + 1] : num_q_tokens;
        const uint32_t num_q_tokens_in_request = q_token_end - q_token_start;
        prefix[request_idx] =
            paged_mqa_request_cost<kSplitKV, kNumQTokensPerTile>(q_token_start, num_q_tokens_in_request, context_lens);
    }
    asc_syncthreads();
    if (num_requests == 0)
        return;

    paged_mqa_prefix_scan(num_requests, prefix, warp_sums);
    const uint32_t total_cost = prefix[num_requests - 1];
    const uint32_t target_cost = thread_idx * (total_cost / kNumCores) + min(thread_idx, total_cost % kNumCores);
    if (thread_idx <= kNumCores && target_cost < total_cost) {
        uint32_t request_idx = 0;
        uint32_t end = num_requests;
        while (request_idx < end) {
            const uint32_t mid = (request_idx + end) / 2;
            if (prefix[mid] <= target_cost)
                request_idx = mid + 1;
            else
                end = mid;
        }

        const uint32_t q_token_start = request_starts[request_idx];
        const uint32_t q_token_end = request_idx + 1 < num_requests ? request_starts[request_idx + 1] : num_q_tokens;
        const uint32_t num_q_tokens_in_request = q_token_end - q_token_start;
        const uint32_t previous_cost = request_idx == 0 ? 0 : prefix[request_idx - 1];
        const uint32_t context_len = simt_context_len(q_token_start, num_q_tokens_in_request, context_lens);
        const uint32_t full_split_cost = paged_mqa_split_cost<kSplitKV, kNumQTokensPerTile>(num_q_tokens_in_request, kSplitKV);
        metadata_ub[metadata_idx] = q_token_start;
        metadata_ub[metadata_idx + 1] = min((target_cost - previous_cost) / full_split_cost,
                                            simt_ceil_div(context_len, kSplitKV) - 1);
    }
    asc_syncthreads();
}

template <uint32_t kSplitKV, uint32_t kNumQTokensPerTile, uint32_t kNumCores>
__simt_vf__ __aicore__ __launch_bounds__(kNumPagedMQAMetadataThreads) inline void paged_mqa_logits_metadata_streaming_vf(
    uint32_t num_q_tokens,
    __gm__ uint32_t* context_lens, __gm__ uint32_t* indices,
    __ubuf__ uint32_t* metadata_ub
) {
    const uint32_t thread_idx = threadIdx.x;
    auto total_cost_ub = metadata_ub + (kNumCores + 1) * 2;
    if (thread_idx == 0) {
        uint32_t total_cost = 0;
        uint32_t q_token_start = 0;
        while (q_token_start < num_q_tokens) {
            uint32_t q_token_end = q_token_start + 1;
            while (q_token_end < num_q_tokens &&
                   load_metadata_input(indices + q_token_end) == load_metadata_input(indices + q_token_start))
                ++q_token_end;
            total_cost += paged_mqa_request_cost<kSplitKV, kNumQTokensPerTile>(
                q_token_start, q_token_end - q_token_start, context_lens);
            q_token_start = q_token_end;
        }
        total_cost_ub[0] = total_cost;
    }
    asc_syncthreads();

    if (thread_idx <= kNumCores) {
        const uint32_t metadata_idx = thread_idx * 2;
        metadata_ub[metadata_idx] = num_q_tokens;
        metadata_ub[metadata_idx + 1] = 0;
        const uint32_t total_cost = total_cost_ub[0];
        const uint32_t target_cost = thread_idx * (total_cost / kNumCores) + min(thread_idx, total_cost % kNumCores);
        if (target_cost < total_cost) {
            uint32_t previous_cost = 0;
            uint32_t q_token_start = 0;
            while (q_token_start < num_q_tokens) {
                uint32_t q_token_end = q_token_start + 1;
                while (q_token_end < num_q_tokens &&
                       load_metadata_input(indices + q_token_end) == load_metadata_input(indices + q_token_start))
                    ++q_token_end;
                const uint32_t num_q_tokens_in_request = q_token_end - q_token_start;
                const uint32_t request_cost = paged_mqa_request_cost<kSplitKV, kNumQTokensPerTile>(
                    q_token_start, num_q_tokens_in_request, context_lens);
                const uint32_t next_cost = previous_cost + request_cost;
                if (target_cost < next_cost) {
                    const uint32_t context_len = simt_context_len(q_token_start, num_q_tokens_in_request, context_lens);
                    const uint32_t full_split_cost = paged_mqa_split_cost<kSplitKV, kNumQTokensPerTile>(num_q_tokens_in_request, kSplitKV);
                    metadata_ub[metadata_idx] = q_token_start;
                    metadata_ub[metadata_idx + 1] = min((target_cost - previous_cost) / full_split_cost,
                                                      simt_ceil_div(context_len, kSplitKV) - 1);
                    break;
                }
                previous_cost = next_cost;
                q_token_start = q_token_end;
            }
        }
    }
    asc_syncthreads();
}

} // namespace deep_gemm

static __aicore__ __attribute__((noinline)) void prepare_metadata(__gm__ int64_t* args) {
#if defined(__DAV_VEC__)
    using namespace deep_gemm;
    const uint32_t active = args[4];
    const uint64_t saved_ctrl = get_ctrl();
    asc_init();
    constexpr uint32_t metadata_bytes = 33 * 2 * sizeof(uint32_t);
    // The persistent AIV SIMT entry provides an 8 KiB shared UB window.
    constexpr uint32_t scratch_bytes = 8 * 1024;
    static_assert(scratch_bytes <= UBSizeBytes, "UB overflow");
    // Only request starts index this short array. Keep cumulative costs
    // in 32 bits and store row offsets in 16 bits so 1024 rows fit.
    static_assert(scratch_bytes / sizeof(uint16_t) < (1u << 16));
    const uint64_t scan_bytes = (uint64_t(active) + kNumPagedMQAMetadataWarps) * sizeof(uint32_t);
    const uint64_t offset = aligned(scan_bytes + uint64_t(active) * sizeof(uint16_t), 32ull);
    auto metadata_ub = reinterpret_cast<__ubuf__ uint32_t*>(0);
    if (offset + metadata_bytes <= scratch_bytes) {
        auto prefix = reinterpret_cast<__ubuf__ uint32_t*>(0);
        auto sums = prefix + active;
        auto starts = reinterpret_cast<__ubuf__ uint16_t*>(sums + kNumPagedMQAMetadataWarps);
        metadata_ub = reinterpret_cast<__ubuf__ uint32_t*>(offset);
        asc_vf_call<paged_mqa_logits_metadata_vf<512, 2, 32>>(
            cce::dim3(kNumPagedMQAMetadataThreads), active, data<uint32_t>(args, 1),
            data<uint32_t>(args, 0), metadata_ub, prefix, starts, sums);
    } else {
        static_assert(metadata_bytes + sizeof(uint32_t) <= scratch_bytes, "UB overflow");
        asc_vf_call<paged_mqa_logits_metadata_streaming_vf<512, 2, 32>>(
            cce::dim3(kNumPagedMQAMetadataThreads), active, data<uint32_t>(args, 1),
            data<uint32_t>(args, 0), metadata_ub);
    }
    asc_sync_pipe(PIPE_ALL);
    asc_copy_ub2gm_align(data<uint32_t>(args, 2), metadata_ub, 1, metadata_bytes,
                        asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 0, 0);
    asc_sync();
    set_ctrl(saved_ctrl);
#endif
}

#if !defined(PREFILL_FP32_HEAD_SUM)
// DeepGEMM-Ascend: fd5d22d8 (paged_sparse_mqa_logits_metadata)
namespace deep_gemm::paged_sparse_mqa_prep {

using namespace layout::paged_sparse_mqa_logits;

inline constexpr uint32_t kPrepThreads = 128;
inline constexpr uint32_t kPrepWarps = kPrepThreads / 32;
inline constexpr uint32_t kRowCapacity = kMaxOutputTokens / 8;  // 2048
// Per-AIV GM scratch layout (uint32 words):
//   gm_workspace:     8448 words (33 KiB, holds grouped token starts up to 4*2048 + 16*7)
//   gm_merge_records: 68 * 3 * 128 = 26112 words (102 KiB)
//   gm_output_map:    4096 words (16 KiB, uint16[4 * 2048])
// Total = 38656 words (151 KiB/AIV -> 9.44 MiB across 64 AIVs, 100% L2-resident).
inline constexpr uint32_t kWorkspaceWords = 8448;
inline constexpr uint32_t kMergeRecordWords = 68 * 3 * kPrepThreads;
inline constexpr uint32_t kOutputMapWords = 4096;
inline constexpr uint32_t kScratchWordsPerAIV = kWorkspaceWords + kMergeRecordWords + kOutputMapWords;

struct LocalHeader {
    uint32_t bucket_counts[kNumBuckets];
    uint32_t bucket_bases[kNumBuckets];
    uint32_t query_bases[kBlockQ][kNumBuckets];
    uint32_t num_padded_blocks, kv_split_begin, kv_split_end;
};
static_assert(sizeof(LocalHeader) <= 512);
// UB layout (all < 8 KiB simpler SIMT UB limit!):
//   [0..512)    : LocalHeader (396 B)
//   [512..4608) : ub_histogram (uint16_t[16 * 128] = 4096 B) OR ub_range_costs (uint64_t[64] = 512 B)
inline constexpr uintptr_t kUbHeaderOffset = 0;
inline constexpr uintptr_t kUbHistogramOffset = 512;
static_assert(kUbHistogramOffset + kNumBuckets * kPrepThreads * sizeof(uint16_t) <= 8192);

template <typename T>
__simt_callee__ __aicore__ inline T warp_prefix_sum_simt(T value, uint32_t lane_idx) {
    for (uint32_t delta = 1; delta < 32; delta <<= 1) {
        const T previous = asc_shfl_up(value, delta);
        if (lane_idx >= delta)
            value += previous;
    }
    return value;
}

template <uint32_t kNumInputs>
__simt_callee__ __aicore__ inline uint32_t sorted_union_partition_gm(
    __gm__ const uint32_t* const* inputs, const uint32_t* num_items, uint32_t thread_idx,
    uint32_t num_threads, uint32_t* input_begins, uint32_t& num_input_items
) {
    constexpr uint32_t kNoKey = 0xffffffffu;
    uint32_t num_active_inputs = 0;
    num_input_items = 0;
    #pragma unroll
    for (uint32_t i = 0; i < kNumInputs; ++i) {
        input_begins[i] = 0;
        num_input_items += num_items[i];
        num_active_inputs += num_items[i] != 0;
    }
    uint32_t partition_begin = thread_idx * num_input_items / num_threads;
    int32_t num_remaining = partition_begin;
    #pragma unroll
    for (uint32_t i = 0; i < kNumInputs; ++i) {
        const uint32_t num_other = num_input_items - num_items[i];
        input_begins[i] = max(partition_begin, num_other) - num_other;
        num_remaining -= input_begins[i];
    }
    const uint32_t shift = (num_active_inputs >= 2) + (num_active_inputs >= 3);
    while (num_remaining > 0) {
        const uint32_t step = max(static_cast<uint32_t>(num_remaining) >> shift, 1u);
        uint32_t keys[kNumInputs], num_steps[kNumInputs], min_key = kNoKey;
        #pragma unroll
        for (uint32_t i = 0; i < kNumInputs; ++i) {
            num_steps[i] = min(step, num_items[i] - input_begins[i]);
            keys[i] = num_steps[i]
                ? asc_ldca(const_cast<__gm__ uint32_t*>(inputs[i] + input_begins[i] + num_steps[i] - 1))
                : kNoKey;
            min_key = min(min_key, keys[i]);
        }
        #pragma unroll
        for (uint32_t i = 0; i < kNumInputs; ++i) {
            const uint32_t num_adv = keys[i] == min_key ? num_steps[i] : 0;
            input_begins[i] += num_adv;
            num_remaining -= num_adv;
        }
    }
    return partition_begin - num_remaining;
}

template <uint32_t kNumInputs>
__simt_callee__ __aicore__ inline uint32_t sorted_union_advance_gm(
    __gm__ const uint32_t* const* inputs, const uint32_t* num_items, uint32_t* input_positions,
    uint32_t* item_positions, uint32_t& key
) {
    constexpr uint32_t kNoKey = 0xffffffffu;
    uint32_t keys[kNumInputs];
    key = kNoKey;
    #pragma unroll
    for (uint32_t i = 0; i < kNumInputs; ++i) {
        keys[i] = input_positions[i] < num_items[i]
            ? asc_ldca(const_cast<__gm__ uint32_t*>(inputs[i] + input_positions[i]))
            : kNoKey;
        key = min(key, keys[i]);
    }
    uint32_t input_mask = 0;
    #pragma unroll
    for (uint32_t i = 0; i < kNumInputs; ++i) {
        item_positions[i] = input_positions[i];
        const bool advance = keys[i] == key;
        input_mask |= static_cast<uint32_t>(advance) << i;
        input_positions[i] += advance;
    }
    return input_mask;
}

__aicore__ inline uint32_t align_q_block_begin_safe(__gm__ int32_t* request_indices, uint32_t query_idx, uint32_t num_q_tokens) {
    if (query_idx >= num_q_tokens)
        return num_q_tokens;
    const int32_t request_idx = request_indices[query_idx];
    if (request_idx < 0)
        return query_idx;
    uint32_t request_begin = query_idx;
    while (request_begin && request_indices[request_begin - 1] == request_idx)
        --request_begin;
    while (query_idx < num_q_tokens && request_indices[query_idx] == request_idx && (query_idx - request_begin) % kBlockQ)
        ++query_idx;
    return query_idx;
}

template <uint32_t kPageKV, uint32_t kNumQBlockQueries>
__simt_callee__ __aicore__ inline void bucket_q_block_interval_gm(
    __gm__ const uint32_t* const* sparse_rows,
    __gm__ uint32_t* gm_workspace, __gm__ uint32_t* gm_merge_records, __gm__ uint16_t* gm_output_map,
    __ubuf__ volatile uint16_t* ub_histogram, __ubuf__ volatile LocalHeader* ub_header,
    uint32_t* query_begins, uint32_t* num_blocks,
    __gm__ int32_t* block_table, __gm__ uint32_t* physical_kv_token_starts, __gm__ uint16_t* mapping
) {
    constexpr uint32_t kSparseBlockKV = 8;
    constexpr uint32_t kBlocksPerPage = kCompactPageTokens / kSparseBlockKV;  // 8
    constexpr uint32_t kNumQBlockBuckets = 1u << kNumQBlockQueries;
    const uint32_t thread_idx = threadIdx.x, lane_idx = thread_idx % 32, warp_idx = thread_idx / 32;
    const uint32_t histogram_idx = thread_idx ^ warp_idx;
    auto ub_bucket_bases = ub_header->bucket_bases;
    constexpr uint32_t kNoKey = 0xffffffffu;

    if constexpr (kNumQBlockQueries == 1) {
        const uint32_t num_query_blocks = num_blocks[0];
        const uint32_t num_aligned_blocks = (num_query_blocks + kBlocksPerPage - 1) / kBlocksPerPage * kBlocksPerPage;
        for (uint32_t block_idx = 2 * thread_idx; block_idx < num_aligned_blocks; block_idx += 2 * kPrepThreads) {
            const uint32_t first_block_idx = block_idx < num_query_blocks
                ? asc_ldca(const_cast<__gm__ uint32_t*>(sparse_rows[0] + query_begins[0] + block_idx)) : 0;
            const uint32_t second_block_idx = block_idx + 1 < num_query_blocks
                ? asc_ldca(const_cast<__gm__ uint32_t*>(sparse_rows[0] + query_begins[0] + block_idx + 1)) : 0;
            const uint32_t first_token = block_idx < num_query_blocks
                ? static_cast<uint32_t>(asc_ldca(block_table + first_block_idx / (kPageKV / kSparseBlockKV))) * kPageKV +
                  (first_block_idx % (kPageKV / kSparseBlockKV)) * kSparseBlockKV
                : kNoKey;
            const uint32_t second_token = block_idx + 1 < num_query_blocks
                ? static_cast<uint32_t>(asc_ldca(block_table + second_block_idx / (kPageKV / kSparseBlockKV))) * kPageKV +
                  (second_block_idx % (kPageKV / kSparseBlockKV)) * kSparseBlockKV
                : kNoKey;
            reinterpret_cast<__gm__ uint64_t*>(physical_kv_token_starts)[block_idx / 2] =
                static_cast<uint64_t>(min(first_token, second_token)) | (static_cast<uint64_t>(max(first_token, second_token)) << 32);
            if (block_idx < num_query_blocks)
                mapping[query_begins[0] + block_idx] = static_cast<uint16_t>(query_begins[0] + block_idx + (first_token > second_token));
            if (block_idx + 1 < num_query_blocks)
                mapping[query_begins[0] + block_idx + 1] = static_cast<uint16_t>(query_begins[0] + block_idx + 1 - (first_token > second_token));
        }
        return;
    }

    for (uint32_t query_mask = 0; query_mask < kNumQBlockBuckets; ++query_mask)
        ub_histogram[query_mask * kPrepThreads + histogram_idx] = 0;

    __gm__ const uint32_t* query_blocks[kBlockQ];
    #pragma unroll
    for (uint32_t q = 0; q < kBlockQ; ++q)
        query_blocks[q] = sparse_rows[q] + query_begins[q];

    uint32_t input_positions[kBlockQ], num_input_blocks;
    uint32_t num_consumed_blocks = sorted_union_partition_gm<kNumQBlockQueries>(
        query_blocks, num_blocks, thread_idx, kPrepThreads, input_positions, num_input_blocks);
    const uint32_t input_end = (thread_idx + 1) * num_input_blocks / kPrepThreads;
    uint32_t num_thread_blocks = 0;
    while (num_consumed_blocks < input_end) {
        uint32_t query_positions[kBlockQ] = {}, block_idx;
        const uint32_t query_mask = sorted_union_advance_gm<kNumQBlockQueries>(
            query_blocks, num_blocks, input_positions, query_positions, block_idx);
        num_consumed_blocks += __popc(query_mask);
        auto merge_rec = gm_merge_records + num_thread_blocks * 3 * kPrepThreads + thread_idx;
        merge_rec[0] = block_idx;
        merge_rec[kPrepThreads] = (query_positions[0] + query_begins[0]) | (query_mask << 12) | ((query_positions[1] + query_begins[1]) << 16);
        merge_rec[2 * kPrepThreads] = (query_positions[2] + query_begins[2]) | ((query_positions[3] + query_begins[3]) << 16);
        ub_histogram[query_mask * kPrepThreads + histogram_idx] =
            static_cast<uint16_t>(ub_histogram[query_mask * kPrepThreads + histogram_idx] + 1);
        ++num_thread_blocks;
    }
    asc_syncthreads();

    // Warp scan over 16 buckets (4 warps * 4 buckets/warp, 4 entries/lane).
    for (uint32_t bucket_idx = warp_idx; bucket_idx < kNumQBlockBuckets; bucket_idx += kPrepWarps) {
        uint32_t num_lane_blocks = 0, thread_counts[kPrepThreads / 32];
        #pragma unroll
        for (uint32_t scan_idx = 0; scan_idx < kPrepThreads / 32; ++scan_idx) {
            const uint32_t thread_offset = lane_idx * (kPrepThreads / 32) + scan_idx;
            const uint32_t cnt = ub_histogram[bucket_idx * kPrepThreads + (thread_offset ^ (thread_offset >> 5))];
            thread_counts[scan_idx] = cnt;
            num_lane_blocks += cnt;
        }
        const uint32_t block_prefix = warp_prefix_sum_simt(num_lane_blocks, lane_idx);
        uint32_t block_offset = block_prefix - num_lane_blocks;
        #pragma unroll
        for (uint32_t scan_idx = 0; scan_idx < kPrepThreads / 32; ++scan_idx) {
            const uint32_t thread_offset = lane_idx * (kPrepThreads / 32) + scan_idx;
            const uint32_t cnt = thread_counts[scan_idx];
            ub_histogram[bucket_idx * kPrepThreads + (thread_offset ^ (thread_offset >> 5))] = static_cast<uint16_t>(block_offset);
            block_offset += cnt;
        }
        if (lane_idx == 31)
            ub_header->bucket_counts[bucket_idx] = block_prefix;
    }
    asc_syncthreads();

    const uint32_t num_bucket_blocks = lane_idx < kNumQBlockBuckets ? ub_header->bucket_counts[lane_idx] : 0;
    if (warp_idx == 0) {
        const uint32_t num_aligned_blocks = (num_bucket_blocks + kBlocksPerPage - 1) / kBlocksPerPage * kBlocksPerPage;
        const uint32_t prefix = warp_prefix_sum_simt(num_aligned_blocks, lane_idx);
        if (lane_idx < kNumBuckets) {
            ub_bucket_bases[lane_idx] = prefix - num_aligned_blocks;
            if (lane_idx >= kNumQBlockBuckets)
                ub_header->bucket_counts[lane_idx] = 0;
        }
        if (lane_idx == 31)
            ub_header->num_padded_blocks = prefix;
    }
    if (warp_idx < kNumQBlockQueries) {
        const uint32_t num_selected_blocks = ((lane_idx >> warp_idx) & 1u) ? num_bucket_blocks : 0;
        const uint32_t prefix = warp_prefix_sum_simt(num_selected_blocks, lane_idx);
        if (lane_idx < kNumBuckets)
            ub_header->query_bases[warp_idx][lane_idx] = prefix - num_selected_blocks;
    }
    asc_syncthreads();

    // Store physical token starts into L2-cached gm_workspace grouped by query_mask.
    for (uint32_t record_idx = 0; record_idx < num_thread_blocks; ++record_idx) {
        auto merge_rec = gm_merge_records + record_idx * 3 * kPrepThreads + thread_idx;
        const uint32_t block_idx = merge_rec[0], query_mask = (merge_rec[kPrepThreads] >> 12) & 15u;
        const uint32_t token_start =
            static_cast<uint32_t>(asc_ldca(block_table + block_idx / (kPageKV / kSparseBlockKV))) * kPageKV +
            (block_idx % (kPageKV / kSparseBlockKV)) * kSparseBlockKV;
        const uint16_t cur_off = ub_histogram[query_mask * kPrepThreads + histogram_idx];
        ub_histogram[query_mask * kPrepThreads + histogram_idx] = static_cast<uint16_t>(cur_off + 1);
        const uint32_t offset = ub_bucket_bases[query_mask] + cur_off;
        gm_workspace[offset] = token_start;
        merge_rec[0] = offset;
    }
    if (thread_idx < kNumQBlockBuckets) {
        const uint32_t bcnt = ub_header->bucket_counts[thread_idx];
        const uint32_t bpad = (bcnt + kBlocksPerPage - 1) / kBlocksPerPage * kBlocksPerPage;
        for (uint32_t b = bcnt; b < bpad; ++b)
            gm_workspace[ub_bucket_bases[thread_idx] + b] = kNoKey;
    }
    asc_threadfence_block();
    asc_syncthreads();

    // Build sorted-pair output mapping into gm_output_map.
    for (uint32_t record_idx = 0; record_idx < num_thread_blocks; ++record_idx) {
        auto merge_rec = gm_merge_records + record_idx * 3 * kPrepThreads + thread_idx;
        const uint32_t offset = merge_rec[0], packed01 = merge_rec[kPrepThreads], packed23 = merge_rec[2 * kPrepThreads];
        const uint32_t query_mask = (packed01 >> 12) & 15u;
        uint32_t query_offsets[kNumQBlockQueries];
        #pragma unroll
        for (uint32_t q = 0; q < kNumQBlockQueries; ++q)
            query_offsets[q] = ub_header->query_bases[q][query_mask];
        const uint32_t bucket_block_idx = offset - ub_bucket_bases[query_mask];
        const uint32_t pair_base = offset & ~1u;
        const uint32_t t0 = reinterpret_cast<__gm__ volatile uint32_t*>(gm_workspace)[pair_base];
        const uint32_t t1 = reinterpret_cast<__gm__ volatile uint32_t*>(gm_workspace)[pair_base + 1];
        const bool swap_pair = t0 > t1;
        const uint32_t sorted_block_idx = bucket_block_idx ^ static_cast<uint32_t>(swap_pair);
        for (uint32_t q = 0; q < kNumQBlockQueries; ++q) {
            if ((query_mask >> q) & 1u) {
                const uint32_t packed = q < 2 ? packed01 : packed23;
                const uint32_t output_block_idx = (packed >> ((q % 2) * 16)) & (kRowCapacity - 1);
                gm_output_map[q * kRowCapacity + query_offsets[q] + sorted_block_idx] = static_cast<uint16_t>(output_block_idx);
            }
        }
    }
    asc_threadfence_block();
    asc_syncthreads();

    const uint32_t num_padded_blocks = ub_header->num_padded_blocks;
    for (uint32_t block_idx = 2 * thread_idx; block_idx < num_padded_blocks; block_idx += 2 * kPrepThreads) {
        const uint32_t first_token = reinterpret_cast<__gm__ volatile uint32_t*>(gm_workspace)[block_idx];
        const uint32_t second_token = reinterpret_cast<__gm__ volatile uint32_t*>(gm_workspace)[block_idx + 1];
        reinterpret_cast<__gm__ uint64_t*>(physical_kv_token_starts)[block_idx / 2] =
            static_cast<uint64_t>(min(first_token, second_token)) | (static_cast<uint64_t>(max(first_token, second_token)) << 32);
    }
    #pragma unroll
    for (uint32_t q = 0; q < kNumQBlockQueries; ++q)
        for (uint32_t block_idx = thread_idx; block_idx < num_blocks[q]; block_idx += kPrepThreads)
            mapping[q * kRowCapacity + query_begins[q] + block_idx] =
                reinterpret_cast<__gm__ volatile uint16_t*>(gm_output_map)[q * kRowCapacity + block_idx];
}

__simt_callee__ __aicore__ inline void emit_bucket_kv_splits_gm(
    __ubuf__ volatile LocalHeader* ub_header, __gm__ uint32_t* kv_splits, uint32_t kv_split_cursor,
    uint32_t query_begin, uint64_t physical_begin, uint32_t* query_begins, uint32_t* query_counts, uint32_t num_q_block_queries
) {
    constexpr uint32_t kSparseBlockKV = 8, kSplitKV = 512;
    constexpr uint32_t kBlocksPerSplitKV = kSplitKV / kSparseBlockKV;  // 64
    constexpr uint32_t kBlocksPerPage = kCompactPageTokens / kSparseBlockKV;  // 8
    const uint32_t lane_idx = threadIdx.x % 32;

    if (num_q_block_queries == 1) {
        const uint32_t num_blocks = query_counts[0], num_kv_splits = (num_blocks + kBlocksPerSplitKV - 1) / kBlocksPerSplitKV;
        if (threadIdx.x == 0)
            ub_header->kv_split_end = kv_split_cursor + num_kv_splits;
        for (uint32_t kv_split_idx = threadIdx.x; kv_split_idx < num_kv_splits; kv_split_idx += kPrepThreads) {
            const uint32_t block_begin = kv_split_idx * kBlocksPerSplitKV;
            const uint32_t num_valid_blocks = min(kBlocksPerSplitKV, num_blocks - block_begin);
            auto kv_split = reinterpret_cast<__gm__ SplitKV*>(reinterpret_cast<__gm__ SplitKVRange*>(kv_splits) + 2 * kNumAICores) + kv_split_cursor + kv_split_idx;
            kv_split->compact_page_idx = static_cast<uint32_t>((physical_begin + block_begin) / kBlocksPerPage);
            kv_split->control = 1u | (num_valid_blocks << SplitKV::kNumBlocksShift) | (1u << SplitKV::kNumQBlockQueriesShift) |
                (kv_split_idx == 0 ? SplitKV::kQBlockBegin : 0u) | (kv_split_idx + 1 == num_kv_splits ? SplitKV::kQBlockEnd : 0u);
            kv_split->query_begin = query_begin;
            kv_split->num_q_block_kv_splits = kv_split_idx == 0 ? num_kv_splits : 0;
            kv_split->map_begins[0] = query_begins[0] + block_begin;
            kv_split->map_begins[1] = 0;
            if (kv_split_idx == 0 || kv_split_idx + 1 == num_kv_splits)
                for (uint32_t q = 0; q < kBlockQ; ++q)
                    kv_split->output_ranges[q] = (query_begins[q] * kSparseBlockKV) | ((query_counts[q] * kSparseBlockKV) << 16);
        }
        return;
    }

    const uint32_t num_blocks = lane_idx < kNumBuckets ? ub_header->bucket_counts[lane_idx] : 0;
    const uint32_t block_base = lane_idx < kNumBuckets ? ub_header->bucket_bases[lane_idx] : 0xffffffffu;
    const uint32_t num_bucket_query_pairs = ((lane_idx & 3) != 0) + ((lane_idx & 12) != 0);
    const uint32_t num_bucket_kv_splits = (num_blocks + kBlocksPerSplitKV - 1) / kBlocksPerSplitKV;
    const uint32_t aiv_idx = (lane_idx & 3) == 0;
    uint32_t query_bases[kBlockQ] = {};
    #pragma unroll
    for (uint32_t q = 0; q < num_q_block_queries; ++q)
        query_bases[q] = lane_idx < kNumBuckets ? ub_header->query_bases[q][lane_idx] : 0;
    const uint32_t shared_prefix = warp_prefix_sum_simt(num_bucket_query_pairs == 2 ? num_bucket_kv_splits : 0u, lane_idx);
    const uint32_t aiv0_prefix = warp_prefix_sum_simt(num_bucket_query_pairs == 1 && aiv_idx == 0 ? num_bucket_kv_splits : 0u, lane_idx);
    const uint32_t aiv1_prefix = warp_prefix_sum_simt(num_bucket_query_pairs == 1 && aiv_idx == 1 ? num_bucket_kv_splits : 0u, lane_idx);
    const uint32_t num_shared_kv_splits = asc_shfl(shared_prefix, 31);
    const uint32_t num_aiv0_kv_splits = asc_shfl(aiv0_prefix, 31), num_aiv1_kv_splits = asc_shfl(aiv1_prefix, 31);
    const uint32_t num_other_aiv_kv_splits = aiv_idx ? num_aiv0_kv_splits : num_aiv1_kv_splits;
    const uint32_t bucket_split_begin = (num_bucket_query_pairs == 2 ? shared_prefix : aiv_idx ? aiv1_prefix : aiv0_prefix) - num_bucket_kv_splits;
    const uint32_t kv_split_end = warp_prefix_sum_simt(num_bucket_kv_splits, lane_idx), num_q_block_kv_splits = asc_shfl(kv_split_end, 31);
    if (threadIdx.x == 0)
        ub_header->kv_split_end = kv_split_cursor + num_q_block_kv_splits;
    for (uint32_t split_base = threadIdx.x - lane_idx; split_base < num_q_block_kv_splits; split_base += kPrepThreads) {
        const uint32_t split_idx = min(split_base + lane_idx, num_q_block_kv_splits - 1);
        uint32_t bucket_idx = 0;
        #pragma unroll
        for (uint32_t step = (1u << num_q_block_queries) / 2; step; step /= 2)
            if (asc_shfl(kv_split_end, bucket_idx + step - 1) <= split_idx)
                bucket_idx += step;
        const uint32_t kv_split_idx = split_idx - asc_shfl(kv_split_end - num_bucket_kv_splits, bucket_idx);
        const uint32_t num_bucket_blocks = asc_shfl(num_blocks, bucket_idx), bucket_base = asc_shfl(block_base, bucket_idx);
        const uint32_t num_query_pairs = ((bucket_idx & 3) != 0) + ((bucket_idx & 12) != 0), kv_split_aiv_idx = (bucket_idx & 3) == 0;
        const uint32_t kv_split_begin = asc_shfl(bucket_split_begin, bucket_idx), num_peer_kv_splits = asc_shfl(num_other_aiv_kv_splits, bucket_idx);
        uint32_t kv_split_query_bases[kBlockQ] = {};
        #pragma unroll
        for (uint32_t q = 0; q < num_q_block_queries; ++q)
            kv_split_query_bases[q] = asc_shfl(query_bases[q], bucket_idx);
        if (split_base + lane_idx >= num_q_block_kv_splits)
            continue;
        const uint32_t block_begin = kv_split_idx * kBlocksPerSplitKV;
        const uint32_t num_valid_blocks = min(kBlocksPerSplitKV, num_bucket_blocks - block_begin);
        const uint32_t local_kv_split_idx = kv_split_begin + kv_split_idx;
        const uint32_t q_block_kv_split_idx = num_query_pairs == 2
            ? local_kv_split_idx
            : num_shared_kv_splits + local_kv_split_idx + min(local_kv_split_idx + kv_split_aiv_idx, num_peer_kv_splits);
        auto kv_split = reinterpret_cast<__gm__ SplitKV*>(reinterpret_cast<__gm__ SplitKVRange*>(kv_splits) + 2 * kNumAICores) + kv_split_cursor + q_block_kv_split_idx;
        kv_split->compact_page_idx = static_cast<uint32_t>(physical_begin / kBlocksPerPage + (bucket_base + block_begin) / kBlocksPerPage);
        kv_split->control = bucket_idx | (num_valid_blocks << SplitKV::kNumBlocksShift) | (num_q_block_queries << SplitKV::kNumQBlockQueriesShift) |
            (q_block_kv_split_idx == 0 ? SplitKV::kQBlockBegin : 0u) | (q_block_kv_split_idx + 1 == num_q_block_kv_splits ? SplitKV::kQBlockEnd : 0u);
        kv_split->query_begin = query_begin;
        kv_split->num_q_block_kv_splits = q_block_kv_split_idx == 0 ? num_q_block_kv_splits : 0;
        if (q_block_kv_split_idx == 0 || q_block_kv_split_idx + 1 == num_q_block_kv_splits)
            for (uint32_t q = 0; q < kBlockQ; ++q)
                kv_split->output_ranges[q] = (query_begins[q] * kSparseBlockKV) | ((query_counts[q] * kSparseBlockKV) << 16);
        for (uint32_t pair_idx = 0; pair_idx < 2; ++pair_idx) {
            const uint32_t query_mask = (bucket_idx >> (pair_idx * 2)) & 3u;
            if (!query_mask) {
                kv_split->map_begins[pair_idx] = 0;
                continue;
            }
            const uint32_t first_query_idx = pair_idx * 2 + (query_mask == 2);
            const uint32_t first_base = query_begins[first_query_idx] + kv_split_query_bases[first_query_idx];
            const uint32_t second_base = query_begins[2 * pair_idx + 1] + kv_split_query_bases[2 * pair_idx + 1];
            const uint32_t first_map_begin = (first_query_idx % 2) * kRowCapacity + first_base + block_begin;
            const uint32_t second_map_begin = query_mask == 3 ? kRowCapacity + second_base + block_begin : 0;
            kv_split->map_begins[pair_idx] = first_map_begin | (second_map_begin << 16);
        }
    }
}

template <uint32_t kPageKV, bool kFullQBlock, uint32_t kNumQBlockQueries>
__simt_vf__ __launch_bounds__(128) inline void build_q_block_interval_vf(
    __gm__ const uint32_t* sparse_indices, uint32_t sparse_stride, uint32_t phys_cap,
    __gm__ uint32_t* gm_scratch, __ubuf__ volatile uint16_t* ub_histogram, __ubuf__ volatile LocalHeader* ub_header,
    uint64_t packed_block_counts, uint32_t cost,
    __gm__ int32_t* block_table_row, __gm__ uint32_t* physical_kv_token_starts,
    __gm__ uint16_t* mapping, __gm__ uint32_t* kv_splits,
    uint32_t query_begin, uint32_t core_idx, uint64_t begin_cost, uint64_t end_cost
) {
    constexpr uint32_t kSparseBlockKV = 8, kSplitKV = 512;
    constexpr uint32_t kBlocksPerSplitKV = kSplitKV / kSparseBlockKV;
    constexpr uint32_t kBlocksPerPage = kCompactPageTokens / kSparseBlockKV;
    const uint32_t thread_idx = threadIdx.x;
    uint32_t kv_split_cursor = ub_header->kv_split_end;
    const bool is_first_q_block = kv_split_cursor == 0;
    uint32_t query_begins[kBlockQ], query_ends[kBlockQ], query_counts[kBlockQ], num_input_blocks = 0;
    __gm__ const uint32_t* sparse_rows[kBlockQ];
    #pragma unroll
    for (uint32_t q = 0; q < kBlockQ; ++q) {
        query_counts[q] = q < kNumQBlockQueries ? static_cast<uint32_t>((packed_block_counts >> (q * 16)) & 65535u) : 0u;
        sparse_rows[q] = sparse_indices + static_cast<uint64_t>(query_begin + (q < kNumQBlockQueries ? q : 0u)) * sparse_stride;
        query_begins[q] = 0;
        query_ends[q] = query_counts[q];
        num_input_blocks += query_counts[q];
    }
    if constexpr (!kFullQBlock) {
        uint32_t num_partition_items;
        if (begin_cost)
            sorted_union_partition_gm<kNumQBlockQueries>(
                sparse_rows, query_counts, static_cast<uint32_t>((begin_cost * num_input_blocks + cost - 1) / cost),
                num_input_blocks, query_begins, num_partition_items);
        if (end_cost < cost)
            sorted_union_partition_gm<kNumQBlockQueries>(
                sparse_rows, query_counts, static_cast<uint32_t>((end_cost * num_input_blocks + cost - 1) / cost),
                num_input_blocks, query_ends, num_partition_items);
    }
    uint32_t input_begin = 0, input_end = 0;
    #pragma unroll
    for (uint32_t q = 0; q < kBlockQ; ++q) {
        query_counts[q] = query_ends[q] - query_begins[q];
        input_begin += query_begins[q];
        input_end += query_ends[q];
    }
    if (input_begin == input_end)
        return;
    const uint32_t max_splits_per_q = get_max_kv_splits_per_q_block(phys_cap, kSparseBlockKV, kSplitKV);
    if (is_first_q_block)
        kv_split_cursor = query_begin * max_splits_per_q + input_begin / kBlocksPerSplitKV + core_idx * kNumBuckets;
    if (thread_idx == 0 && is_first_q_block)
        ub_header->kv_split_begin = kv_split_cursor;
    const uint64_t physical_begin = static_cast<uint64_t>(query_begin) * (phys_cap + kPhysicalBlockSlack) +
        (input_begin / kBlocksPerPage) * kBlocksPerPage + core_idx * get_boundary_blocks(kSparseBlockKV);
    auto gm_workspace = gm_scratch;
    auto gm_merge_records = gm_workspace + kWorkspaceWords;
    auto gm_output_map = reinterpret_cast<__gm__ uint16_t*>(gm_merge_records + kMergeRecordWords);
    bucket_q_block_interval_gm<kPageKV, kNumQBlockQueries>(
        sparse_rows, gm_workspace, gm_merge_records, gm_output_map, ub_histogram, ub_header,
        query_begins, query_counts, block_table_row,
        physical_kv_token_starts + physical_begin, mapping + static_cast<uint64_t>(query_begin) * kRowCapacity);
    emit_bucket_kv_splits_gm(
        ub_header, kv_splits, kv_split_cursor, query_begin, physical_begin, query_begins, query_counts, kNumQBlockQueries);
}

struct PrepareCursor {
    uint64_t total_cost, cost_prefix;
    uint32_t prepare_idx;
};

__simt_vf__ __launch_bounds__(32) inline void init_and_find_prepare_range_vf(
    __ubuf__ volatile uint64_t* ub_range_costs, __ubuf__ volatile LocalHeader* ub_header, uint32_t aiv_idx
) {
    const uint32_t lane_idx = threadIdx.x, core_idx = aiv_idx / 2;
    if (lane_idx == 0)
        ub_header->kv_split_begin = ub_header->kv_split_end = 0;
    uint64_t lane_costs[2], cost_prefixes[2];
    #pragma unroll
    for (uint32_t b = 0; b < 2; ++b) {
        lane_costs[b] = lane_idx + b * 32 < 2 * kNumAICores ? ub_range_costs[lane_idx + b * 32] : 0;
        cost_prefixes[b] = warp_prefix_sum_simt(lane_costs[b], lane_idx);
    }
    cost_prefixes[1] += asc_shfl(cost_prefixes[0], 31);
    const uint64_t total_cost = asc_shfl(cost_prefixes[1], 31);
    const uint64_t search_cost = (total_cost * core_idx + kNumAICores - 1) / kNumAICores;
    auto ub_cursor = reinterpret_cast<__ubuf__ volatile PrepareCursor*>(ub_range_costs);
    if (lane_idx == 0) {
        ub_cursor->total_cost = total_cost;
        if (search_cost >= total_cost) {
            ub_cursor->cost_prefix = total_cost;
            ub_cursor->prepare_idx = 2 * kNumAICores;
        }
    }
    #pragma unroll
    for (uint32_t b = 0; b < 2; ++b) {
        if (cost_prefixes[b] - lane_costs[b] <= search_cost && search_cost < cost_prefixes[b]) {
            ub_cursor->cost_prefix = cost_prefixes[b] - lane_costs[b];
            ub_cursor->prepare_idx = lane_idx + b * 32;
        }
    }
}

__simt_vf__ __launch_bounds__(32) inline void publish_kv_split_range_vf(
    __gm__ SplitKVRange* range, __ubuf__ volatile LocalHeader* ub_header
) {
    if (threadIdx.x == 0) {
        const uint64_t bounds = static_cast<uint64_t>(ub_header->kv_split_begin) |
                                (static_cast<uint64_t>(ub_header->kv_split_end) << 32);
        asc_stcg(reinterpret_cast<__gm__ uint64_t*>(range), bounds);
        asc_threadfence();
    }
}

template <uint32_t kPageKV>
__aicore__ inline void build_aiv_interval_impl(__gm__ int64_t* args, uint32_t aiv_idx, uint32_t scratch_slot, uint32_t num_q_tokens) {
    const uint32_t core_idx = aiv_idx / 2, aiv_idx_in_core = aiv_idx % 2;
    auto pool_t = reinterpret_cast<__gm__ Tensor*>(args[0]);
    auto table_t = reinterpret_cast<__gm__ Tensor*>(args[2]);
    const uint32_t pool_stride = static_cast<uint32_t>(pool_t->strides[0]);
    const uint32_t pool_cap = static_cast<uint32_t>(pool_t->shapes[1]);
    const uint32_t phys_cap = aligned(pool_cap, 8u);
    const uint64_t table_stride = static_cast<uint64_t>(table_t->strides[0]);
    auto sparse_indices = reinterpret_cast<__gm__ const uint32_t*>(data<int32_t>(args, 0));
    auto request_indices = data<int32_t>(args, 1);
    auto block_table = data<int32_t>(args, 2);
    auto q_block_stats = reinterpret_cast<__gm__ QBlockStats*>(data<int32_t>(args, 3));
    auto range_costs = reinterpret_cast<__gm__ uint64_t*>(data<int64_t>(args, 4));
    auto physical_kv_token_starts = reinterpret_cast<__gm__ uint32_t*>(data<int32_t>(args, 6));
    auto mapping = reinterpret_cast<__gm__ uint16_t*>(data<int16_t>(args, 7));
    auto kv_splits = reinterpret_cast<__gm__ uint32_t*>(data<int32_t>(args, 8));
    auto gm_scratch = reinterpret_cast<__gm__ uint32_t*>(data<int32_t>(args, 9)) +
                      static_cast<uint64_t>(scratch_slot) * kScratchWordsPerAIV;

    auto ub_header = reinterpret_cast<__ubuf__ LocalHeader*>(kUbHeaderOffset);
    auto ub_histogram = reinterpret_cast<__ubuf__ uint16_t*>(kUbHistogramOffset);
    auto ub_range_costs = reinterpret_cast<__ubuf__ uint64_t*>(kUbHistogramOffset);

    if (aiv_idx == scratch_slot)
        asc_dcci_entire_out();
    copy_gm_to_ub(ub_ptr<uint32_t>(1, 4 * kNumAICores, kUbHistogramOffset),
                  reinterpret_cast<__gm__ uint32_t*>(range_costs),
                  1, 16 * kNumAICores, 16 * kNumAICores, 16 * kNumAICores);
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
    asc_vf_call<init_and_find_prepare_range_vf>(cce::dim3(32), ub_range_costs, ub_header, aiv_idx);
    asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
    asc_ub_dcci_single(ub_range_costs);

    auto ub_cursor = reinterpret_cast<__ubuf__ volatile PrepareCursor*>(ub_range_costs);
    const uint64_t total_cost = ub_cursor->total_cost;
    const uint64_t cost_begin = (total_cost * core_idx + kNumAICores - 1) / kNumAICores;
    const uint64_t cost_end = (total_cost * (core_idx + 1) + kNumAICores - 1) / kNumAICores;
    uint64_t cost_prefix = ub_cursor->cost_prefix;
    uint32_t query_begin = num_q_tokens;
    if (ub_cursor->prepare_idx < 2 * kNumAICores) {
        const uint32_t query_start = (static_cast<uint64_t>(ub_cursor->prepare_idx) * num_q_tokens + 2 * kNumAICores - 1) / (2 * kNumAICores);
        query_begin = align_q_block_begin_safe(request_indices, query_start, num_q_tokens);
    }

    const auto count_selected_blocks = [&](__gm__ QBlockStats* stats, uint64_t prefix) __aicore__ {
        const uint32_t cost = stats->cost;
        if (!cost || prefix + cost <= cost_begin)
            return uint64_t{0};
        const uint64_t packed = stats->packed_block_counts[0] | (static_cast<uint64_t>(stats->packed_block_counts[1]) << 32);
        uint64_t n = 0;
        #pragma unroll
        for (uint32_t q = 0; q < kBlockQ; ++q)
            n += (packed >> (q * 16)) & 65535u;
        if (cost_begin <= prefix && prefix + cost <= cost_end)
            return n;
        const uint64_t overlap = min(prefix + cost, cost_end) - max(prefix, cost_begin);
        return (overlap * n + cost - 1) / cost;
    };

    uint64_t num_core_blocks = 0;
    for (uint32_t q = query_begin; q < num_q_tokens && cost_prefix < cost_end;) {
        num_core_blocks += count_selected_blocks(q_block_stats + q, cost_prefix);
        cost_prefix += q_block_stats[q].cost;
        q += q_block_stats[q].num_q_block_queries;
    }

    cost_prefix = ub_cursor->cost_prefix;
    uint64_t block_prefix = 0;
    for (uint32_t q = query_begin; q < num_q_tokens && cost_prefix < cost_end;) {
        auto stats = q_block_stats + q;
        const uint32_t num_q_block_queries = stats->num_q_block_queries, cost = stats->cost;
        const uint64_t num_blocks_in_q = count_selected_blocks(stats, cost_prefix);
        const bool is_second_aiv = 2 * block_prefix + num_blocks_in_q >= num_core_blocks;
        block_prefix += num_blocks_in_q;
        if (!aiv_idx_in_core && is_second_aiv)
            break;
        if (cost && cost_prefix + cost > cost_begin && aiv_idx_in_core == is_second_aiv) {
            const uint64_t packed = stats->packed_block_counts[0] | (static_cast<uint64_t>(stats->packed_block_counts[1]) << 32);
            const int32_t req_id = request_indices[q];
            __gm__ int32_t* bt_row = block_table + static_cast<uint64_t>(req_id) * table_stride;
            const auto build_q_block = [&]<bool kFullQBlock, uint32_t kNumQ>() __aicore__ {
                asc_vf_call<build_q_block_interval_vf<kPageKV, kFullQBlock, kNumQ>>(
                    cce::dim3(kPrepThreads), sparse_indices, pool_stride, phys_cap,
                    gm_scratch, ub_histogram, ub_header, packed, cost, bt_row,
                    physical_kv_token_starts, mapping, kv_splits, q, core_idx,
                    cost_begin > cost_prefix ? cost_begin - cost_prefix : 0,
                    min(static_cast<uint64_t>(cost), cost_end - cost_prefix));
            };
            const bool full_q = cost_begin <= cost_prefix && cost_prefix + cost <= cost_end;
            if (full_q) {
                if (num_q_block_queries == 1) build_q_block.template operator()<true, 1>();
                else if (num_q_block_queries == 2) build_q_block.template operator()<true, 2>();
                else if (num_q_block_queries == 3) build_q_block.template operator()<true, 3>();
                else build_q_block.template operator()<true, 4>();
            } else {
                if (num_q_block_queries == 1) build_q_block.template operator()<false, 1>();
                else if (num_q_block_queries == 2) build_q_block.template operator()<false, 2>();
                else if (num_q_block_queries == 3) build_q_block.template operator()<false, 3>();
                else build_q_block.template operator()<false, 4>();
            }
        }
        cost_prefix += cost;
        q += num_q_block_queries;
    }
    asc_vf_call<publish_kv_split_range_vf>(
        cce::dim3(32), reinterpret_cast<__gm__ SplitKVRange*>(kv_splits) + aiv_idx, ub_header);
}

static __aicore__ __attribute__((noinline)) void run_reindex_build(__gm__ int64_t* args) {
    const uint64_t saved_ctrl = get_ctrl();
    asc_init();
    const uint32_t worker = get_block_idx(args);
    const uint32_t workers = get_block_num(args);
    auto pool_t = reinterpret_cast<__gm__ Tensor*>(args[0]);
    const int64_t active_i64 = args[10];
    const uint32_t max_tokens = static_cast<uint32_t>(pool_t->shapes[0]);
    const uint32_t num_q_tokens = active_i64 > 0 ? min(static_cast<uint32_t>(active_i64), max_tokens) : 0u;
    if (num_q_tokens == 0) {
        if (worker == 0) {
            auto ranges = reinterpret_cast<__gm__ uint64_t*>(data<int32_t>(args, 8));
            for (uint32_t i = 0; i < 2 * kNumAICores; ++i)
                asc_store_dev(ranges + i, uint64_t{0});
        }
        asc_sync_pipe(PIPE_ALL);
        asc_sync();
        set_ctrl(saved_ctrl);
        return;
    }
    auto key_t = reinterpret_cast<__gm__ Tensor*>(args[5]);
    for (uint32_t aiv_idx = worker; aiv_idx < 2 * kNumAICores; aiv_idx += workers) {
        if (key_t->shapes[1] == 64) build_aiv_interval_impl<64>(args, aiv_idx, worker, num_q_tokens);
        else build_aiv_interval_impl<128>(args, aiv_idx, worker, num_q_tokens);
        asc_sync_pipe(PIPE_ALL);
    }
    asc_sync();
    set_ctrl(saved_ctrl);
}

}  // namespace deep_gemm::paged_sparse_mqa_prep
#endif  // !PREFILL_FP32_HEAD_SUM

#endif  // __DAV_VEC__
// Externs pack Tensor pointers before scalar arguments. A shorter signature
// stores its mode where longer signatures have a non-null Tensor pointer.
// All 10/11-tensor signatures place the mode in slot 11.
extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
#if defined(__DAV_VEC__)
    if (args[3] == kMetadata) {
        prepare_metadata(args);
        return;
    }
    if (args[3] == kPool) {
        using namespace topk_select_ascend;
        const int64_t capacity = reinterpret_cast<__gm__ Tensor*>(args[kPoolIndicesArg])->shapes[1];
        const int64_t active = args[4];
        if (capacity <= 512) select_rows<Topk512Config, false, true>(args, capacity, active);
        else if (capacity <= 1024) select_rows<Topk1024Config, false, true>(args, capacity, active);
        else select_rows<Topk4096Config, false, true>(args, capacity < 2048 ? capacity : 2048, active);
        return;
    }
    if (args[kModeArg] == kAttention) {
        if (args[kSortedArg]) select_rows<topk_select_ascend::Topk512Config, true, true>(args, 512, args[kActiveArg]);
        else select_rows<topk_select_ascend::Topk512Config, true, false>(args, 512, args[kActiveArg]);
        return;
    }
#if !defined(PREFILL_FP32_HEAD_SUM)
    if (args[5] == kIndexQRopeFp4) {
        index_q_rope::run_index_q_rope_fp4(args);
        return;
    }
    if (args[7] == kReindexSelect) {
        select_reindex_rows(args);
        return;
    }
    if (args[11] == kReindexPlan) {
        run_reindex_plan(args);
        return;
    }
    if (args[11] == kReindexBuild) {
        deep_gemm::paged_sparse_mqa_prep::run_reindex_build(args);
        return;
    }
#endif
#endif
#if !defined(PREFILL_FP32_HEAD_SUM)
    if (args[11] == kReindexFirst) {
        deep_gemm::run_reindex_score<true>(args);
        return;
    }
    if (args[11] == kReindexReuse) {
        deep_gemm::run_reindex_score<false>(args);
        return;
    }
#endif
    if (args[11] == kScoreCandidates) score<true>(args);
    else score<false>(args);
}
