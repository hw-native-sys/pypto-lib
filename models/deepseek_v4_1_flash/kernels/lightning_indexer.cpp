// Copyright (c) PyPTO Contributors.
// SPDX-License-Identifier: CANN-Open-Software-License-2.0 AND MIT

// Native indexer for DeepSeek V4.1. Each PyPTO extern selects one section at
// compile time: projection, metadata, score, select, candidates, map or gather.
// Prefill and Decode share the page layout and MQA pipeline below.

// MQA, metadata, projection and pipeline: DeepGEMM-Ascend, fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7.
// https://github.com/deepseek-ai/DeepGEMM-Ascend
// BF16 TopK: DeepSelect, e90f113014a2b8ad49082ecc4829c4511b1e9c13.
// https://github.com/deepseek-ai/DeepSelect

/*
 * CANN Open Software License Agreement Version 2.0
 *
 * This CANN Open Software License Agreement Version 2.0 (hereinafter referred to as this "Agreement") is a legal agreement between you and Huawei, and it governs your use, modification, or distribution of CANN Open Software (hereinafter referred to as "Software"). Please read this Agreement carefully.
 *
 * If you are entering into this Agreement on behalf of a company or other legal entity, you represent that you have the legal authority to bind that entity to this Agreement, in which case "you" will mean the entity you represent.
 *
 * BY DOWNLOADING, INSTALLING, OR USING THE SOFTWARE, YOU AGREE YOU HAVE FULLY UNDERSTOOD AND ACCEPTED THE TERMS CONTAINED HEREIN. IF YOU DO NOT AGREE TO ANY OF THE TERMS OF THIS AGREEMENT, OR IF YOU DO NOT QUALIFY FOR AGREEING TO THIS AGREEMENT, YOU ARE NOT AUTHORIZED TO AND SHALL NOT DOWNLOAD, INSTALL, OR MAKE ANY USE OF THE SOFTWARE.
 *
 * 1. Definition
 *
 * 1.1   Software means the APIs, source code files, binaries, and related documents of Compute Architecture for Neural Networks("CANN") that are licensable by Huawei, and provided and licensed under this Agreement.
 *
 * 1.2   Huawei AI Processors mean AI chipsets (i) branded with "Ascend", "Kirin"," Yueying" or other brands owned or controlled by Huawei; or (ii) manufactured (including have manufactured), supplied (including have supplied) or designed (including have designed) by Huawei.
 *
 * 2.  Grant of Intellectual Property Rights
 * 2.1 Subject to the terms and conditions of this Agreement, including your full compliance thereof, Huawei hereby grants you a limited, worldwide, royalty-free, non-transferable, non-sublicensable, and revocable license for you to (i) download, use, modify, integrate, and distribute the Software or its derivative works for the purpose of developing software solely for use in systems with Huawei AI Processors and/or Software, and (ii) distribute any software developed based upon Software and/or its derivative works solely for use in systems with Huawei AI Processors and/or Software.
 *
 * 3.  Restrictions
 * 3.1 You are not authorized to, and shall not use, modify, or distribute this Software or its derivative works for any other purposes than those expressly permitted by this Agreement. You shall not make any use of the Software or its derivative works to develop or distribute any software for use in systems with processors other than Huawei AI Processors. All rights not expressly granted herein are expressly reserved by Huawei.
 *
 * 3.2 You are not authorized to, and shall not remove, obscure, or alter any copyright or other notices in this Software or any part of it.
 *
 * 3.3 Distribution Restrictions
 * You may distribute the Software or its derivative works in any medium, whether in source or executable forms, for the purpose stipulated in Section 2; provided that you provide recipients with a copy of this Agreement, and retain all notices in the Software.
 *
 * 4. Disclaimer of Warranty and Limitation of Liability
 * THE SOFTWARE IS PROVIDED WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED. IN NO EVENT SHALL HUAWEI OR ANY OTHER COPYRIGHT HOLDER BE LIABLE TO YOU FOR ANY DAMAGES, INCLUDING, BUT NOT LIMITED TO ANY DIRECT, OR INDIRECT, SPECIAL OR CONSEQUENTIAL DAMAGES ARISING FROM YOUR USE OR INABILITY TO USE THE SOFTWARE, IN WHOLE OR IN PART, NO MATTER HOW IT IS CAUSED OR THE LEGAL THEORY IT IS BASED ON, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGES.
 *
 * 5. Termination
 * 5.1 This Agreement will continue to apply until terminated by either you or Huawei as described below:
 * a．You may terminate this Agreement by ceasing your use of the Software;
 * b.  Huawei may at any time, terminate this Agreement if: (i) you fail to comply with any term of this Agreement; or (ii) you directly or indirectly initiate any legal proceeding against any individual or entity by alleging that the Software or any part of it infringes your intellectual property rights.
 * 5.2 By termination, all the rights granted to you under this Agreement are terminated, and you shall cease to use and delete this Software or any derivative works immediately. All rights granted to you under this Agreement shall hereby be void ab initio in the event of termination in accordance with Section 5.1. b above. Huawei reserves the right to pursue any and all legal remedies available to enforce the terms and conditions of this Agreement or to protect Huawei’s intellectual property rights for such breach or violation. All provisions shall survive the termination of this Agreement except for Section 2 and Section 3.3.
 *
 * 6. MISCELLANEOUS
 * If the application of any provision of this Agreement to any particular facts or circumstances is held to be invalid or unenforceable by a court of competent jurisdiction, then (a) the validity and enforceability of such provision as applied to any other particular facts or circumstances and the validity of other provisions of this Agreement shall not in any way be affected or impaired thereby and (b) such provision shall be enforced to the maximum extent possible so as to affect the intent of the you and Huawei and reformed without further action by you and Huawei to the extent necessary to make such provision valid and enforceable.
 *
 * END OF THE TERMS AND CONDITIONS
 */
/*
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
/*
 * MIT License
 *
 * Copyright (c) 2025 DeepSeek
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
#if defined(INDEXER_PROJECTION)
#include <cstdint>
#if defined(__CPU_SIM)
#include <algorithm>
#include <bit>
#include <cmath>
#endif
#include <c_api/asc_simd.h>
#include <pto/pto-inst.hpp>
#include "tensor.h"
#include "intrinsic.h"
#endif

#if defined(INDEXER_SCORE)
#include "intrinsic.h"
#include "tensor.h"
#include <kernel_operator.h>
#endif

#if defined(INDEXER_SELECT)
#include <bit>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include <adv_api/sort/sort.h>
#include <c_api/asc_simd.h>
#include <kernel_operator.h>

#include "intrinsic.h"
#include "tensor.h"
#endif

#if defined(INDEXER_CANDIDATES) || defined(INDEXER_MAP) || defined(INDEXER_GATHER)
#include "tensor.h"
#include "intrinsic.h"
#endif

#if defined(INDEXER_PROJECTION) || defined(INDEXER_SCORE) || defined(INDEXER_CANDIDATES) || defined(INDEXER_GATHER)
#include <cstdint>

#include "intrinsic.h"
#include "tensor.h"

namespace indexer_metadata {

// Dense packs two planes as [2 * rows, 2] bytes, sparse stores [rows, 4].
// Match the scorer's live row count: a Decode rank can use less than its Q capacity.
// Each pair encodes two group-32 scales for one half of an FP4 head.
__aicore__ inline uint64_t scale_pair_byte_offset(__gm__ Tensor* sf, uint64_t row, uint32_t pair, uint64_t rows) {
    if (sf->shapes[1] == 2)
        return (pair * rows + row) * sf->strides[0];
    return row * sf->strides[0] + pair * 2;
}

// Fused index cache page/row folding, `slot / page_rows` and `slot % page_rows`.
template <typename T>
__aicore__ inline T page_of(T slot, T page_rows) {
    return slot / page_rows;
}

template <typename T>
__aicore__ inline T row_in_page(T slot, T page_rows) {
    return slot % page_rows;
}

// DeepInfer pages contain all FP4 rows followed by all four-byte UE8M0 rows.
// Compute the two byte offsets together, for both publication and sparse reads.
struct IndexRow {
    uint64_t payload;
    uint64_t scale;
};

__aicore__ inline IndexRow index_row(uint64_t slot, uint64_t page_rows) {
    const uint64_t base = page_of(slot, page_rows) * page_rows * 68;
    const uint64_t row = row_in_page(slot, page_rows);
    return {base + row * 64, base + page_rows * 64 + row * 4};
}

// Candidate block/token folding, `block * block_size` and `token / block_size`.
template <typename T>
__aicore__ inline T block_token_offset(T block, T block_size) {
    return block * block_size;
}

template <typename T>
__aicore__ inline T token_block(T token, T block_size) {
    return token / block_size;
}

}  // namespace indexer_metadata
#endif

#if defined(INDEXER_PROJECTION) || defined(INDEXER_METADATA) || defined(INDEXER_SCORE) || defined(INDEXER_CANDIDATES) || defined(INDEXER_MAP)
#include <cstddef>
#include <cstdint>
#include <utility>

#include <c_api/asc_simd.h>
#include <utils/debug/asc_assert.h>
#include <simt_api/asc_simt.h>

#include "intrinsic.h"
#include "tensor.h"

// ----------------------------------------------------------------------------------------------
// include/deep_gemm/common.hpp
// ----------------------------------------------------------------------------------------------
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


// The device compiler (bisheng) defines __CCE__ and provides __aicore__ / __gm__. On the
// host these are not keywords, so define them away — this lets a handful of small types
// (e.g. gm_ptr below) be shared verbatim between host and device translation units.
#ifndef __CCE__
#define __aicore__
#define __gm__
#endif

#if defined(__CCE__) || defined(__CLION_IDE__)
#define DG_DEVICE_CODE 1
#define DG_GM_PTR(T) __gm__ T*
#else
#define DG_GM_PTR(T) void*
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

namespace simt {

template <typename T1, typename T2>
__simt_callee__ __aicore__ constexpr auto ceil_div(T1 a, T2 b) -> decltype(a + b) { return (a + b - 1) / b; }

template <typename T1, typename T2>
__simt_callee__ __aicore__ constexpr auto align(T1 a, T2 b) -> decltype(a + b) { return simt::ceil_div(a, b) * b; }

} // namespace simt
#endif

template <typename T1, typename T2>
__aicore__ constexpr auto aligned(T1 a, T2 b) -> decltype(a + b) { return (a + b - 1) / b * b; }

// Ascend 950DT core topology
inline constexpr uint32_t kNumAICores = 32;
inline constexpr uint32_t kNumAIVs = 2 * kNumAICores;
inline constexpr uint32_t kNumLocalityDomains = 2;
inline constexpr uint32_t kNumAICoresPerDomain = kNumAICores / kNumLocalityDomains;

inline constexpr uint32_t L1SizeBytes = 512 * 1024;   // L1 per core
inline constexpr uint32_t L0ASizeBytes = 64 * 1024;   // L0A
inline constexpr uint32_t L0BSizeBytes = 64 * 1024;   // L0B
inline constexpr uint32_t L0CSizeBytes = 256 * 1024;  // L0C (fp32 accumulator)
inline constexpr uint32_t UBSizeBytes = 256 * 1024;   // UB
inline constexpr uint64_t L2CacheSizeBytes = 128ull * 1024 * 1024;  // L2 cache
inline constexpr uint32_t kDataBlockBytes = 32;
inline constexpr uint32_t kDCacheLineBytes = 64;
inline constexpr uint32_t kL2SectorBytes = 128;
inline constexpr uint32_t kNumArgCopies = 8;
inline constexpr uint32_t kArgCopyStrideBytes = 512;
inline constexpr uint32_t kNumPipeEvents = 8;
inline constexpr uint32_t kNumBufMutexes = 32;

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

// ----------------------------------------------------------------------------------------------
// include/deep_gemm/ascend/tile_ptr.hpp
// ----------------------------------------------------------------------------------------------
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

// ----------------------------------------------------------------------------------------------
// include/deep_gemm/ascend/copy.hpp
// ----------------------------------------------------------------------------------------------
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

template <uint32_t kNumBatch = 1, typename dtype_t>
__aicore__ inline void copy_ub_to_gm(
    __gm__ dtype_t* dst_ptr, __ubuf__ dtype_t* src_ptr,
    uint64_t shape_m, uint64_t shape_n,
    uint64_t dst_stride_bytes,
    asc_store_l2_cache_mode l2_ctrl = asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
    uint64_t dst_batch_stride_bytes = 0, uint64_t src_batch_stride_bytes = 0
) {
    if constexpr (kNumBatch >= 2) {
        asc_set_ub2gm_loop_size(kNumBatch, 1);
        asc_set_ub2gm_loop1_stride(src_batch_stride_bytes, dst_batch_stride_bytes);
    }
    asc_copy_ub2gm_align(dst_ptr, src_ptr,
                         /* burst_num */ shape_m,
                         /* burst_len */ shape_n * sizeof(dtype_t),
                         l2_ctrl,
                         /* burst_dst_stride */ dst_stride_bytes,
                         /* burst_src_stride */ shape_n * sizeof(dtype_t));
    if constexpr (kNumBatch >= 2)
        asc_set_ub2gm_loop_size(1, 1);
}

template <uint32_t kNumBatch = 1, typename T>
__aicore__ inline void copy_gm_to_ub(
    ub_ptr<T> dst, __gm__ T* src,
    uint32_t n_rows, uint32_t n_cols_bytes,
    uint64_t src_stride_bytes, uint32_t dst_stride_bytes,
    asc_load_l2_cache_mode l2_ctrl = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
    uint8_t right_padding = 0,
    bool enable_constant_pad = false,
    uint64_t dst_batch_stride_bytes = 0, uint64_t src_batch_stride_bytes = 0
) {
    if constexpr (kNumBatch >= 2) {
        asc_set_gm2ub_loop_size(kNumBatch, 1);
        asc_set_gm2ub_loop1_stride(src_batch_stride_bytes, dst_batch_stride_bytes);
    }
    asc_copy_gm2ub_align(dst.ptr(), src, n_rows, n_cols_bytes, 0, right_padding, enable_constant_pad, l2_ctrl,
                         src_stride_bytes, dst_stride_bytes);
    if constexpr (kNumBatch >= 2)
        asc_set_gm2ub_loop_size(1, 1);
}

template <uint32_t kNumBatch = 1, typename T, Major M>
__aicore__ inline void copy_gm_to_ub(
    ub_ptr<T> dst, gm_ptr<T, M> src,
    uint32_t valid_m, uint32_t valid_k,
    asc_load_l2_cache_mode l2_ctrl = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
    bool enable_constant_pad = false,
    uint64_t dst_batch_stride_bytes = 0, uint64_t src_batch_stride_bytes = 0
) {
    const uint32_t rows = M == Major::K ? valid_m : valid_k;
    const uint32_t cols = M == Major::K ? valid_k : valid_m;
    constexpr uint32_t kBlockElems = 32 / sizeof(T);
    const uint8_t right_padding = static_cast<uint8_t>((kBlockElems - cols % kBlockElems) % kBlockElems);
    copy_gm_to_ub<kNumBatch>(dst, src.ptr(), rows, cols * sizeof(T), src.stride_outer * sizeof(T), dst.shape_n * sizeof(T),
                            l2_ctrl, right_padding, enable_constant_pad, dst_batch_stride_bytes, src_batch_stride_bytes);
}

template <uint32_t kNumBatch = 1, typename dtype_t>
__aicore__ inline void copy_gm_to_ub(
    __ubuf__ dtype_t* dst_ptr, __gm__ dtype_t* src_ptr,
    uint64_t shape_m, uint64_t shape_n,
    uint64_t src_stride_bytes,
    asc_load_l2_cache_mode l2_ctrl = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
    uint64_t dst_batch_stride_bytes = 0, uint64_t src_batch_stride_bytes = 0
) {
    copy_gm_to_ub<kNumBatch>(ub_ptr<dtype_t>(shape_m, shape_n, reinterpret_cast<uintptr_t>(dst_ptr)), src_ptr,
                            shape_m, shape_n * sizeof(dtype_t), src_stride_bytes, shape_n * sizeof(dtype_t),
                            l2_ctrl, 0, false, dst_batch_stride_bytes, src_batch_stride_bytes);
}

template <uint32_t kNumBatch = 1, typename T>
__aicore__ inline void copy_gm_to_ub(
    ub_ptr<T> dst, __gm__ T* src,
    uint64_t src_stride_bytes,
    asc_load_l2_cache_mode l2_ctrl = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
    uint64_t dst_batch_stride_bytes = 0, uint64_t src_batch_stride_bytes = 0
) {
    copy_gm_to_ub<kNumBatch>(dst, src, dst.shape_m, dst.shape_n * sizeof(T), src_stride_bytes, dst.shape_n * sizeof(T),
                            l2_ctrl, 0, false, dst_batch_stride_bytes, src_batch_stride_bytes);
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
        set_l0c_nz2dn(src.shape_m * src.shape_n, n_elems * dst.shape_n);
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
        set_l0c_nz2dn(src.shape_m * src.shape_n, n_elems * dst_stride_elems);
    } else {
        asc_set_l0c2gm_nz2nd(1, 0, 0);
    }
    asc_copy_l0c2gm(dst, src.ptr(), n_elems, m_elems, dst_stride_elems, src.shape_m, l2_ctrl, unit_flag, quant_mode,
                    relu ? asc_relu_pre_mode::NORMAL : asc_relu_pre_mode::NONE, false, !transpose_out, transpose_out,
                    false);
}

template <uint32_t kNumBatch = 1, typename T>
__aicore__ inline void copy_ub_to_gm(
    __gm__ T* dst, ub_ptr<T> src,
    uint32_t n_rows, uint32_t n_cols,
    uint64_t dst_stride_bytes,
    asc_store_l2_cache_mode l2_ctrl = asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
    uint64_t dst_batch_stride_bytes = 0, uint64_t src_batch_stride_bytes = 0
) {
    if constexpr (kNumBatch >= 2) {
        asc_set_ub2gm_loop_size(kNumBatch, 1);
        asc_set_ub2gm_loop1_stride(src_batch_stride_bytes, dst_batch_stride_bytes);
    }
    asc_copy_ub2gm_align(dst, src.ptr(), n_rows, n_cols * sizeof(T), l2_ctrl, dst_stride_bytes,
                         src.shape_n * sizeof(T));
    if constexpr (kNumBatch >= 2)
        asc_set_ub2gm_loop_size(1, 1);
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
        asc_mmad_mx(l0c.ptr(), l0a.ptr(), l0b.ptr(), shape_m, shape_k, shape_n, unit_flag, true,
                    false, clear_C);
    } else {
        asc_mmad(l0c.ptr(), l0a.ptr(), l0b.ptr(), shape_m, shape_k, shape_n, unit_flag, true,
                 false, clear_C);
    }
}

} // namespace deep_gemm

// ----------------------------------------------------------------------------------------------
// include/deep_gemm/ascend/sync.hpp
// ----------------------------------------------------------------------------------------------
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

// ----------------------------------------------------------------------------------------------
// include/deep_gemm/ascend.hpp
// ----------------------------------------------------------------------------------------------
// Device primitives, split by abstraction layer:
//   tile_ptr — operand_ptr / result_ptr (shape-carrying device pointers) + l*_ptr aliases
//   copy     — GM/L1/L0/UB data movement, scale-factor load, mad, quant-mode inference
//   sync     — intra-block / flag / ffts synchronization

namespace deep_gemm {

// Read this core's 512B-aligned slice from launch_replicated() without emitting whole-struct DC_PRELOADI.
template <typename T>
__aicore__ __forceinline__ const T& get_replicated_args() {
    static_assert(sizeof(T) <= kArgCopyStrideBytes and alignof(T) <= kArgCopyStrideBytes and
                  kNumArgCopies > 0 and (kNumArgCopies & (kNumArgCopies - 1)) == 0);
    uint32_t idx = asc_get_block_idx();
    if DG_IS_AIV { idx = kNumAICores + idx * 2 + asc_get_sub_block_id(); }
    return *reinterpret_cast<const T*>(
        static_cast<uintptr_t>(get_para_base()) + (idx & (kNumArgCopies - 1)) * kArgCopyStrideBytes);
}

} // namespace deep_gemm

// ----------------------------------------------------------------------------------------------
// include/deep_gemm/scheduler.hpp
// ----------------------------------------------------------------------------------------------
// Work assignment shared by GEMM kernels.


namespace deep_gemm {

// Block scheduler. Each cube core independently walks the global (m_block, n_block) grid
// via `get_next_block`, which hands out the persistent block index
// `(++current_iter) * kNumCores + core_id` and maps it to a tile.
//
//   GemmType::Normal — single flat M×N grid, GROUP_M swizzle + N-first snake for L2
//     locality; m/n tails fall back to row-major.
//
//   GemmType::MGroupedContiguousWithPsumLayout — MoE m-grouped, "contiguous" layout. A
//     [M, K] / D [M, N] are one flat buffer with each group's rows concatenated; group g's
//     valid rows occupy [align(psum[g-1], BLOCK_M), psum[g]) in the global M space (group 0
//     starts at 0), where psum = grouped_layout is the prefix-sum-of-actual-rows array of
//     length num_groups. B/SFB are per-group ([G, ...]); the group index is exposed via
//     get_group_idx() for their GM offset. FRAC_MN row groups
//     are balanced across the same number of valid m-blocks. The last valid M block
//     reports output padding rows to the epilogue for zeroing.
//
//   GemmType::KGroupedContiguousWithPsumLayout — MoE k-grouped. A [total_k, M] / B
//     [total_k, N] are single flat buffers with each group's K-elements concatenated
//     (each group's K aligned to BLOCK_K); D [G, M, N] is per-group. grouped_layout[i] =
//     cumulative end K of group i (psum convention). All groups share the same M×N block
//     grid but differ in K-loop length (current_shape_k). A/B K-indexing uses
//     get_k_idx_base() as offset; D uses get_group_idx() * shape_m * shape_n; SF uses
//     get_sf_idx_base() * shape_mn as offset.
//
//     Because each core's persistent block index is monotonically increasing, the cumsum
//     walk (current_group_idx etc.) only ever advances forward within a core — re-running
//     it from the cached state for each new (larger) block index is correct.
//
//   GemmType::Batched — standard batched matmul D[b] = A[b] @ B[b]^T. Every batch has the
//     SAME regular M×N×K, so the grid is the Normal M×N grid replicated `num_groups` (=
//     batch) times. The batch index is block_idx / num_blocks; the in-batch index reuses
//     the Normal swizzle. A/B/D and SFA/SFB all offset by the batch (in the kernel, using
//     each operand's runtime per-batch stride); get_batch_idx() exposes the batch.

// Map a flat block index to (m_block, n_block) with the GROUP_M swizzle, optional N XOR
// and super-row snake. Shared by `Scheduler` and kernels that dispatch their own groups.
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

template <
    GemmType kGemmType,
    uint32_t BLOCK_M, uint32_t BLOCK_N,
    uint32_t kNumCores,
    uint32_t kAlignment=256u,
    uint32_t kGroupM = 4, bool kXorN = true, bool kSnake = true
>
struct Scheduler {
    static_assert(kGroupM == 4 || kGroupM == 8, "kGroupM must be 4 or 8");

    int current_iter;
    uint32_t core_id;
    uint32_t shape_m;
    uint32_t shape_n;
    uint32_t num_m_blocks;
    uint32_t num_n_blocks;
    uint32_t num_blocks;       // total valid (m, n) blocks (Normal only)

    __gm__ int32_t* grouped_layout;   // prefix-sum, length num_groups
    uint32_t num_groups;

    uint32_t current_group_idx = 0;       // group the current block belongs to

    // m-grouped only
    uint32_t last_psum_m = 0;             // align(psum[group-1], BLOCK_M) = current group start row
    uint32_t current_psum_m = 0;          // psum[group] = current group's valid end row
    uint32_t current_m_block_cumsum = 0;  // # valid M tasks in previous groups
    uint32_t num_m_fractals_per_block = 0;
    uint32_t num_larger_m_blocks = 0;
    uint32_t num_m_padding = 0;           // final block's FRAC_MN padding rows

    // k-grouped only
    uint32_t current_shape_k = 0;         // per-group K length
    uint32_t last_psum_k = 0;             // align(psum[group-1], kAlignment) = current group start K
    uint32_t current_psum_k = 0;          // psum[group] = current group's valid end K
    uint32_t current_sf_k_cumsum = 0;     // cumulative SF-K offset (K/64)
    uint32_t current_k_block_cumsum = 0;  // # MxN blocks consumed by all previous K groups

    // batched only
    uint32_t current_batch_idx = 0;       // batch the current block belongs to

    // Normal constructor (no grouping).
    __aicore__ Scheduler(uint32_t core_id, uint32_t shape_m, uint32_t shape_n)
        : Scheduler(core_id, shape_m, shape_n, nullptr, 0) {}

    // Grouped constructor: grouped_layout/num_groups are ignored for Normal.
    __aicore__ Scheduler(uint32_t core_id, uint32_t shape_m, uint32_t shape_n,
                                __gm__ int32_t* grouped_layout_, uint32_t num_groups_)
        : current_iter(-1), core_id(core_id),
          shape_m(shape_m), shape_n(shape_n),
          num_m_blocks(ceil_div(shape_m, BLOCK_M)),
          num_n_blocks(ceil_div(shape_n, BLOCK_N)),
          num_blocks(ceil_div(shape_m, BLOCK_M) * ceil_div(shape_n, BLOCK_N)),
          grouped_layout(grouped_layout_), num_groups(num_groups_)
    {
        if constexpr (kGemmType == GemmType::MGroupedContiguousWithPsumLayout) {
            // Group 0 starts at row 0; its valid end is psum[0].
            update_m_group();
        } else if constexpr (kGemmType == GemmType::KGroupedContiguousWithPsumLayout) {
            // Group 0 starts at K 0; its valid end is psum[0].
            current_psum_k = static_cast<uint32_t>(grouped_layout[0]);
            current_shape_k = current_psum_k;
        }
    }

    // Valid blocks balance FRAC_MN rows within each expert.
    __aicore__ uint32_t get_global_m_idx(uint32_t m_block_idx) const {
        if constexpr (kGemmType == GemmType::MGroupedContiguousWithPsumLayout) {
            const uint32_t group_m_block_idx = m_block_idx - last_psum_m / BLOCK_M;
            return last_psum_m + (group_m_block_idx * num_m_fractals_per_block + min(group_m_block_idx, num_larger_m_blocks)) * FRAC_MN;
        } else {
            return m_block_idx * BLOCK_M;
        }
    }

    __aicore__ uint32_t get_global_n_idx(uint32_t n_block_idx) const {
        return n_block_idx * BLOCK_N;
    }

    // The group index of the block returned by the most recent get_next_block.
    __aicore__ uint32_t get_group_idx() const { return current_group_idx; }

    // The batch index of the block returned by the most recent get_next_block (Batched).
    __aicore__ uint32_t get_batch_idx() const { return current_batch_idx; }

    // K-grouped: cumsum offsets for A/B and SF indexing.
    __aicore__ uint32_t get_k_idx_base() const { return last_psum_k; }
    __aicore__ uint32_t get_sf_idx_base() const { return current_sf_k_cumsum; }

    // Valid rows of an m-block
    __aicore__ uint32_t get_actual_m(uint32_t m_block_idx) const {
        if constexpr (kGemmType == GemmType::MGroupedContiguousWithPsumLayout) {
            const uint32_t group_m_block_idx = m_block_idx - last_psum_m / BLOCK_M;
            const uint32_t actual_m = (num_m_fractals_per_block + (group_m_block_idx < num_larger_m_blocks)) * FRAC_MN;
            return actual_m - (group_m_block_idx + 1 == num_m_blocks ? num_m_padding : 0);
        } else {
            return min(shape_m - m_block_idx * BLOCK_M, BLOCK_M);
        }
    }
    __aicore__ uint32_t get_num_padding_rows(uint32_t m_block_idx) const {
        if constexpr (kGemmType == GemmType::MGroupedContiguousWithPsumLayout) {
            if (m_block_idx - last_psum_m / BLOCK_M + 1 == num_m_blocks)
                return aligned(current_psum_m, kAlignment) - current_psum_m;
        }
        return 0;
    }

    __aicore__ uint32_t get_actual_n(uint32_t n_block_idx) const {
        return min(shape_n - n_block_idx * BLOCK_N, BLOCK_N);  // caller computes the Normal n-tail from shape_n
    }

    __aicore__ bool get_next_block(uint32_t& m_block_idx, uint32_t& n_block_idx) {
        uint32_t block_idx = static_cast<uint32_t>(++current_iter) * kNumCores + core_id;

        if constexpr (kGemmType == GemmType::MGroupedContiguousWithPsumLayout) {
            static_assert(kAlignment == BLOCK_M);
            while (true) {
                if (block_idx < (current_m_block_cumsum + num_m_blocks) * num_n_blocks)
                    break;
                if (++current_group_idx == num_groups)
                    return false;
                update_m_group();
            }
            // Map the in-group block index through the same swizzle, then shift the m-block
            // to its global position (last_psum_m is BLOCK_M-aligned so the divide is exact).
            uint32_t in_group_idx = block_idx - current_m_block_cumsum * num_n_blocks;
            get_swizzled_block(in_group_idx, num_m_blocks, m_block_idx, n_block_idx);
            m_block_idx += last_psum_m / BLOCK_M;
            return true;
        } else if constexpr (kGemmType == GemmType::KGroupedContiguousWithPsumLayout) {
            // Advance groups until block_idx lands in the current group's block range.
            // All groups share the same M×N grid, so each group spans exactly num_blocks.
            while (true) {
                if (current_shape_k > 0 and block_idx < current_k_block_cumsum + num_blocks)
                    break;
                if (++current_group_idx == num_groups)
                    return false;
                last_psum_k = aligned(current_psum_k, kAlignment);
                current_psum_k = static_cast<uint32_t>(grouped_layout[current_group_idx]);
                current_sf_k_cumsum = last_psum_k / MX_SF_DIVISOR;
                if (current_shape_k > 0) // if shape_k == 0, there are no blocks to consume, so don't increment the cumsum
                    current_k_block_cumsum += num_blocks;
                current_shape_k = current_psum_k - last_psum_k;
            }
            uint32_t in_group_idx = block_idx - current_k_block_cumsum;
            get_swizzled_block(in_group_idx, num_m_blocks, m_block_idx, n_block_idx);
            return true;
        } else if constexpr (kGemmType == GemmType::Batched) {
            // Regular batch dim: each batch spans the full num_blocks M×N grid. (num_groups
            // carries the batch count.) Map block_idx to its batch + in-batch swizzle.
            current_batch_idx = block_idx / num_blocks;
            if (current_batch_idx >= num_groups)
                return false;
            uint32_t in_batch_idx = block_idx - current_batch_idx * num_blocks;
            get_swizzled_block(in_batch_idx, num_m_blocks, m_block_idx, n_block_idx);
            return true;
        } else {
            if (block_idx >= num_blocks)
                return false;
            get_swizzled_block(block_idx, num_m_blocks, m_block_idx, n_block_idx);
            return true;
        }
    }

private:
    __aicore__ void update_m_group() {
        last_psum_m = aligned(current_psum_m, kAlignment);
        current_psum_m = static_cast<uint32_t>(grouped_layout[current_group_idx]);
        if (current_group_idx != 0)
            current_m_block_cumsum += num_m_blocks;
        const uint32_t num_tokens = current_psum_m - last_psum_m;
        num_m_blocks = ceil_div(num_tokens, BLOCK_M);
        const uint32_t num_m_fractals = ceil_div(num_tokens, FRAC_MN);
        num_m_fractals_per_block = num_m_blocks ? num_m_fractals / num_m_blocks : 0;
        num_larger_m_blocks = num_m_blocks ? num_m_fractals % num_m_blocks : 0;
        num_m_padding = num_m_fractals * FRAC_MN - num_tokens;
    }

    // Map a (group-local) block index to (m_block_idx, n_block_idx) using the GROUP_M
    // swizzle + N-first snake. `local_num_m_blocks` is the m-block count for this region
    // (the whole grid for Normal, the current group for m-grouped).
    __aicore__ void get_swizzled_block(uint32_t block_idx, uint32_t local_num_m_blocks,
                                              uint32_t& m_block_idx, uint32_t& n_block_idx) const {
        ::deep_gemm::swizzled_block(block_idx, local_num_m_blocks, num_n_blocks,
                                    kGroupM, kXorN, kSnake, m_block_idx, n_block_idx);
    }
};

} // namespace deep_gemm

// ----------------------------------------------------------------------------------------------
// include/deep_gemm/scheduler/mqa_logits.hpp
// ----------------------------------------------------------------------------------------------
namespace deep_gemm {

template <uint32_t kNumQTokensPerBlock, uint32_t SPLIT_KV, uint32_t kNumCores>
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

        // TODO: Consider metadata-based partitioning by issued MAD/FIX work for uneven CP KV ranges.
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
        num_kv_splits = ceil_div(end - kv_token_base, SPLIT_KV);
        return true;
    }

    __aicore__ uint32_t get_q_base(uint32_t q_block_idx) const {
        return q_block_idx * kNumQTokensPerBlock;
    }
    __aicore__ uint32_t get_num_q_tokens_in_block(uint32_t q_block_idx) const {
        return min(kNumQTokensPerBlock, num_q_tokens - get_q_base(q_block_idx));
    }
    // KV token bounds use global query indices.
    __aicore__ uint32_t get_kv_token_begin(uint32_t q_idx) const {
        return cu_seq_len_k_start[q_idx];
    }
    __aicore__ uint32_t get_kv_token_end(uint32_t q_idx) const {
        return cu_seq_len_k_end[q_idx];
    }
    // NOTES: SF strides are in int16_t elements, not bytes.
    __aicore__ uint32_t get_q_sf_stride() const {
        return num_q_tokens * num_heads;
    }
    __aicore__ uint32_t get_kv_token_offset(uint32_t kv_token_base, uint32_t split_idx) const {
        return kv_token_base + split_idx * SPLIT_KV;
    }
    __aicore__ uint32_t get_num_kv_block_tokens(uint32_t kv_token_base, uint32_t split_idx) const {
        const uint32_t offset = get_kv_token_offset(kv_token_base, split_idx);
        return offset < block_kv_end ? min(SPLIT_KV, block_kv_end - offset) : 0;
    }
    __aicore__ uint32_t get_kv_sf_stride() const {
        return num_kv_tokens;
    }
};

} // namespace deep_gemm

// ----------------------------------------------------------------------------------------------
// include/deep_gemm/scheduler/paged_mqa_logits.hpp
// ----------------------------------------------------------------------------------------------
namespace deep_gemm {

struct PagedMQARequestInfo {
    uint32_t q_token_start;
    uint32_t num_q_tokens;
    uint32_t context_len;
    uint32_t num_q_blocks;
};

__host_aicore__ constexpr uint32_t mqa_request_context_len(uint32_t q, uint32_t count, __gm__ uint32_t* context_lens) {
    return context_lens[q + count - 1];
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

template <uint32_t kNumQTokensPerBlock, uint32_t SPLIT_KV, uint32_t kPageSizeValue, uint32_t kNumHeads>
struct PagedMQALogitsScheduler {
    static constexpr uint32_t kPageSize = kPageSizeValue;

    uint32_t num_q_tokens;
    __gm__ uint32_t* context_lens;
    __gm__ uint32_t* indices;
    __gm__ uint32_t* block_table;
    uint32_t block_table_row_stride;
    uint64_t kv_page_stride_bytes;
    uint32_t q_token_idx;
    uint32_t kv_token_idx;
    uint32_t end_q_token_idx;
    uint32_t end_kv_token_idx;
    PagedMQARequestInfo request;
    uint32_t current_q_block_idx = 0;

    __aicore__ PagedMQALogitsScheduler(
        uint32_t core_id, uint32_t num_q_tokens,
        __gm__ uint32_t* context_lens, __gm__ uint32_t* indices,
        __gm__ uint32_t* metadata, __gm__ uint32_t* block_table,
        uint32_t block_table_row_stride, uint64_t kv_page_stride_bytes
    ):
        num_q_tokens(num_q_tokens),
        context_lens(context_lens),
        indices(indices),
        block_table(block_table),
        block_table_row_stride(block_table_row_stride),
        kv_page_stride_bytes(kv_page_stride_bytes) {
        const uint32_t metadata_idx = core_id * 2;
        // Metadata KV offsets are in tokens, aligned to SPLIT_KV.
        q_token_idx = metadata[metadata_idx];
        kv_token_idx = metadata[metadata_idx + 1];
        end_q_token_idx = metadata[metadata_idx + 2];
        end_kv_token_idx = metadata[metadata_idx + 3];
        if (!done())
            request = make_paged_mqa_request<kNumQTokensPerBlock>(q_token_idx, num_q_tokens, context_lens, indices);
    }

    __aicore__ bool done() const {
        return q_token_idx >= num_q_tokens ||
               (q_token_idx == end_q_token_idx && kv_token_idx >= end_kv_token_idx);
    }
    __aicore__ bool next_q_block(uint32_t& q_block_idx, uint32_t& kv_token_base, uint32_t& num_kv_splits) {
        while (!done()) {
            const uint32_t kv_token_end = request.q_token_start == end_q_token_idx ? end_kv_token_idx : request.context_len;
            if (current_q_block_idx == request.num_q_blocks) {
                current_q_block_idx = 0;
                kv_token_idx = kv_token_end;
            }
            if (kv_token_idx < kv_token_end) {
                q_block_idx = current_q_block_idx++;
                kv_token_base = kv_token_idx;
                num_kv_splits = ceil_div(kv_token_end - kv_token_idx, SPLIT_KV);
                return true;
            }
            if (request.q_token_start == end_q_token_idx)
                break;
            q_token_idx = request.q_token_start + request.num_q_tokens;
            kv_token_idx = 0;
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
    // KV token bounds use global query indices.
    __aicore__ uint32_t get_kv_token_begin(uint32_t) const {
        return 0;
    }
    __aicore__ uint32_t get_kv_token_end(uint32_t q_idx) const {
        return context_lens[q_idx];
    }
    // NOTES: SF strides are in int16_t elements, not bytes.
    __aicore__ uint32_t get_q_sf_stride() const {
        return num_q_tokens * kNumHeads;
    }
    __aicore__ uint32_t get_kv_token_offset(uint32_t kv_token_base, uint32_t split_idx) const {
        return kv_token_base + split_idx * SPLIT_KV;
    }
    __aicore__ uint32_t get_num_kv_block_tokens(uint32_t kv_token_base, uint32_t split_idx) const {
        const uint32_t offset = get_kv_token_offset(kv_token_base, split_idx);
        return offset < request.context_len ? min(SPLIT_KV, request.context_len - offset) : 0;
    }
    __aicore__ uint32_t get_physical_page(uint32_t kv_token_base, uint32_t split_idx, uint32_t compact_page) const {
        const uint32_t logical_page_idx = get_kv_token_offset(kv_token_base, split_idx) / kPageSize + compact_page;
        return block_table[static_cast<uint64_t>(request.q_token_start) * block_table_row_stride +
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
    __aicore__ uint64_t get_kv_page_offset_bytes(uint32_t physical_page) const {
        return physical_page * kv_page_stride_bytes;
    }
};

} // namespace deep_gemm

// ----------------------------------------------------------------------------------------------
// include/deep_gemm/layout/sparse_mqa_logits.hpp
// ----------------------------------------------------------------------------------------------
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

// ----------------------------------------------------------------------------------------------
// include/deep_gemm/scheduler/sparse_mqa_logits.hpp
// ----------------------------------------------------------------------------------------------
namespace deep_gemm {

struct SparseMQALogitsTask {
    uint32_t query_begin, num_q_block_queries;
    uint32_t kv_split_begin, kv_split_end;
};

template <uint32_t kSparseBlockKV>
struct SparseMQALogitsScheduler {
    __aicore__ SparseMQALogitsScheduler(
        uint32_t core_idx, __gm__ layout::sparse_mqa_logits::QBlockHeader* q_block_headers,
        __gm__ layout::sparse_mqa_logits::ScheduleBoundary* schedule
    ):
        q_block_headers(q_block_headers),
        next_query_idx(schedule[core_idx].query_begin), next_kv_split_idx(schedule[core_idx].kv_split_begin),
        end_query_idx(schedule[core_idx + 1].query_begin), end_kv_split_idx(schedule[core_idx + 1].kv_split_begin) {}

    __aicore__ bool peek(SparseMQALogitsTask& task) const {
        if (next_query_idx > end_query_idx ||
            (next_query_idx == end_query_idx && next_kv_split_idx >= end_kv_split_idx))
            return false;
        const auto header = q_block_headers + next_query_idx;
        constexpr uint32_t kBlocksPerSplitKV = layout::sparse_mqa_logits::kSplitKV / kSparseBlockKV;
        task = {next_query_idx, header->num_q_block_queries, next_kv_split_idx,
                next_query_idx == end_query_idx ? end_kv_split_idx : (header->num_merged_kv_blocks + kBlocksPerSplitKV - 1) / kBlocksPerSplitKV};
        return true;
    }

    __aicore__ bool next(SparseMQALogitsTask& task) {
        if (!peek(task))
            return false;
        next_query_idx += task.num_q_block_queries;
        next_kv_split_idx = 0;
        return true;
    }

private:
    __gm__ layout::sparse_mqa_logits::QBlockHeader* q_block_headers;
    uint32_t next_query_idx, next_kv_split_idx, end_query_idx, end_kv_split_idx;
};

} // namespace deep_gemm

// ----------------------------------------------------------------------------------------------
// include/deep_gemm/simd/sparse_mqa_logits.hpp
// ----------------------------------------------------------------------------------------------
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

// ----------------------------------------------------------------------------------------------
// include/deep_gemm/utils/simt.hpp
// ----------------------------------------------------------------------------------------------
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
template <uint32_t kNumInputs, typename Rows>
__simt_callee__ __aicore__ inline uint32_t sorted_union_partition(
    Rows inputs, const uint32_t* num_items, uint32_t thread_idx,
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
            keys[input_idx] = num_steps[input_idx] ? inputs[input_idx][input_begins[input_idx] + num_steps[input_idx] - 1] : kNoKey;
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

template <uint32_t kNumInputs, typename Rows>
__simt_callee__ __aicore__ inline uint32_t sorted_union_advance(
    Rows inputs, const uint32_t* num_items, uint32_t* input_positions,
    uint32_t* item_positions, uint32_t& key) {
    constexpr uint32_t kNoKey = 0xffffffffu;
    uint32_t keys[kNumInputs];
    key = kNoKey;
    #pragma unroll
    for (uint32_t input_idx = 0; input_idx < kNumInputs; ++input_idx) {
        keys[input_idx] = input_positions[input_idx] < num_items[input_idx] ? inputs[input_idx][input_positions[input_idx]] : kNoKey;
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

// Runtime-query-count variants used by paged_sparse_mqa_logits_metadata. Keeping one implementation avoids
// duplicating the complete union/merge path for each QBlock query count and reduces the VF stack footprint.
__simt_callee__ __aicore__ inline uint32_t sorted_union_partition_runtime(
    __ubuf__ volatile uint32_t** ub_inputs, const uint32_t* num_items, uint32_t thread_idx,
    uint32_t num_threads, uint32_t* input_begins, uint32_t& num_input_items, uint32_t num_inputs) {
    constexpr uint32_t kNoKey = 0xffffffffu;
    uint32_t num_active_inputs = 0;
    num_input_items = 0;
    for (uint32_t input_idx = 0; input_idx < num_inputs; ++input_idx) {
        input_begins[input_idx] = 0;
        num_input_items += num_items[input_idx];
        num_active_inputs += num_items[input_idx] != 0;
    }
    uint32_t partition_begin = thread_idx * num_input_items / num_threads;
    int32_t num_remaining = partition_begin;
    for (uint32_t input_idx = 0; input_idx < num_inputs; ++input_idx) {
        const uint32_t num_other_items = num_input_items - num_items[input_idx];
        input_begins[input_idx] = max(partition_begin, num_other_items) - num_other_items;
        num_remaining -= input_begins[input_idx];
    }
    const uint32_t shift = (num_active_inputs >= 2) + (num_active_inputs >= 3);
    while (num_remaining > 0) {
        const uint32_t step = max(static_cast<uint32_t>(num_remaining) >> shift, 1u);
        uint32_t keys[4], num_steps[4], min_key = kNoKey;
        for (uint32_t input_idx = 0; input_idx < num_inputs; ++input_idx) {
            num_steps[input_idx] = min(step, num_items[input_idx] - input_begins[input_idx]);
            keys[input_idx] = num_steps[input_idx] ? ub_inputs[input_idx][input_begins[input_idx] + num_steps[input_idx] - 1] : kNoKey;
            min_key = min(min_key, keys[input_idx]);
        }
        for (uint32_t input_idx = 0; input_idx < num_inputs; ++input_idx) {
            const uint32_t num_advanced = keys[input_idx] == min_key ? num_steps[input_idx] : 0;
            input_begins[input_idx] += num_advanced;
            num_remaining -= num_advanced;
        }
    }
    return partition_begin - num_remaining;
}

__simt_callee__ __aicore__ inline uint32_t sorted_union_advance_runtime(
    __ubuf__ volatile uint32_t** ub_inputs, const uint32_t* num_items, uint32_t* input_positions,
    uint32_t* item_positions, uint32_t& key, uint32_t num_inputs) {
    constexpr uint32_t kNoKey = 0xffffffffu;
    uint32_t keys[4];
    key = kNoKey;
    for (uint32_t input_idx = 0; input_idx < num_inputs; ++input_idx) {
        keys[input_idx] = input_positions[input_idx] < num_items[input_idx] ? ub_inputs[input_idx][input_positions[input_idx]] : kNoKey;
        key = min(key, keys[input_idx]);
    }
    uint32_t input_mask = 0;
    for (uint32_t input_idx = 0; input_idx < num_inputs; ++input_idx) {
        item_positions[input_idx] = input_positions[input_idx];
        const bool advance = keys[input_idx] == key;
        input_mask |= static_cast<uint32_t>(advance) << input_idx;
        input_positions[input_idx] += advance;
    }
    return input_mask;
}

} // namespace deep_gemm
#endif

#if defined(INDEXER_SCORE) || defined(INDEXER_CANDIDATES)
namespace deep_gemm {
__simd_vf__ inline void fill_count(__ubuf__ int32_t* count, int32_t value) {
    const auto full = pset_b32(PAT_ALL);
    vector_int32_t values;
    vdup(values, value, full, MODE_ZEROING);
    vsts(values, count, 0, NORM_B32, full);
}

// Reduce one chunk of up to kMaxTokens scores into eight-wide block maxima.
// `scratch` holds one float per block of the chunk; `dst` receives them as bf16.
__simd_vf__ inline void block_max_8(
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
        vcmp_eq(not_nan, value, value, full);
        vmins(value, value, 3.3895313892515355e38f, full, MODE_ZEROING);
        vsel(value, value, positive_inf, not_nan);
        vcgmax(maximum, value, full);
        vcmp_eq(block_has_nan, maximum, positive_inf, reduced);
        vadds(blocks, lane, block_begin + chunk * 8, reduced, MODE_ZEROING);
        vcmps_eq(newest, blocks, last_block, reduced);
        vsel(maximum, quiet_nan, maximum, block_has_nan);
        vsel(maximum, positive_inf, maximum, newest);
        vsts(maximum, scratch, chunk * 8, NORM_B32, reduced);
    }
    mem_bar(VST_VLD);
    uint32_t remaining = (valid_tokens + 7) >> 3;
    const uint16_t vectors = (remaining + 63) / 64;
    for (uint16_t i = 0; i < vectors; ++i) {
        const auto live = plt_b32(remaining, POST_UPDATE);
        vlds(maximum, scratch, i * 64, NORM);
        vcvt(packed, maximum, live, ROUND_R, RS_DISABLE, PART_EVEN);
        vsts(packed, dst, i * 64, PK_B32, live);
    }
}

}  // namespace deep_gemm
#endif

#if defined(INDEXER_SELECT) || defined(INDEXER_MAP)
namespace decode_index {
constexpr uint32_t kIndexWidth = 512;

// V4.1 candidate blocks cover 8 tokens. 1M context needs at most 16K pages
// for a 64-row page. No SIMT shared-memory launch override is required.
constexpr uint32_t kPoolBlocks = 2048;
constexpr uint32_t kMaxPages = 16384;

template <uint32_t kPageBits, bool kRestore>
__simd_vf__ inline void map_decode_row(
    __ubuf__ int32_t* indices, __ubuf__ int32_t* pool, __ubuf__ int32_t* pages,
    __ubuf__ int32_t* result, int32_t length, uint32_t capacity, uint32_t width
) {
    const auto full = pset_b32(PAT_ALL);
    vector_int32_t invalid, mask7, page_mask;
    vdup(invalid, -1, full, MODE_ZEROING);
    vdup(mask7, 7, full, MODE_ZEROING);
    vdup(page_mask, (1 << kPageBits) - 1, full, MODE_ZEROING);
    for (uint16_t start = 0; start < kIndexWidth; start += 64) {
        vector_int32_t rank, logical, lane, page, physical;
        vector_uint32_t table_index;
        vector_bool active, valid_block, valid_page, valid;
        vci(rank, static_cast<int32_t>(start), INC_ORDER);
        vcmps_lt(active, rank, length, full);
        if constexpr (kRestore) {
            vector_int32_t compact, block;
            vector_uint32_t slot;
            vector_bool valid_slot;
            vlds(compact, indices, start, NORM);
            // Logical right shift maps negative sentinels above the capacity.
            vshrs(slot, reinterpret_cast<vector_uint32_t&>(compact), 3, full, MODE_ZEROING);
            vcmps_lt(valid_slot, slot, capacity, active);
            vgather2(block, pool, slot, valid_slot);
            vcmps_ge(valid_block, block, 0, valid_slot);
            vshls(logical, block, 3, full, MODE_ZEROING);
            vand(lane, compact, mask7, full, MODE_ZEROING);
            vor(logical, logical, lane, full, MODE_ZEROING);
        } else {
            vlds(logical, indices, start, NORM);
            vcmps_ge(valid_block, logical, 0, active);
        }
        vshrs(table_index, reinterpret_cast<vector_uint32_t&>(logical), kPageBits, full, MODE_ZEROING);
        vcmps_lt(valid_page, table_index, width, valid_block);
        vgather2(page, pages, table_index, valid_page);
        vcmps_ge(valid, page, 0, valid_page);
        vshls(physical, page, kPageBits, full, MODE_ZEROING);
        vand(lane, logical, page_mask, full, MODE_ZEROING);
        vor(physical, physical, lane, full, MODE_ZEROING);
        vsel(physical, physical, invalid, valid);
        vsts(physical, result, start, NORM_B32, full);
    }
}

}  // namespace decode_index
#endif

// Index Q, weight projection, and publication of quantized Q/K.
#if defined(INDEXER_PROJECTION)
namespace deep_gemm {

template <
    uint32_t SHAPE_N, uint32_t SHAPE_K,
    uint32_t BLOCK_M, uint32_t BLOCK_N, uint32_t BLOCK_K,
    uint32_t MAD_M, uint32_t MAD_N, uint32_t MAD_K,
    uint32_t kNumL1Stages, uint32_t kNumL0Stages, uint32_t kNumCores
>
__aicore__ inline void bf16_gemm_nt_direct_entry(
    gm_ptr<bfloat16_t, Major::K> gm_a, gm_ptr<bfloat16_t, Major::K> gm_b, gm_ptr<bfloat16_t, Major::K> gm_d,
    uint32_t shape_m, uint32_t core_id
) {
    constexpr uint32_t shape_n = SHAPE_N, shape_k = SHAPE_K;
    constexpr uint32_t num_mad_cd_stages = (BLOCK_M / MAD_M) * (BLOCK_N / MAD_N);
    constexpr auto kL2CtrlA = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;
    constexpr auto kL2CtrlB = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;
    constexpr auto kL2CtrlStoreCd = asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM;

    constexpr l1_ptr<bfloat16_t, Major::K> l1a(BLOCK_M, BLOCK_K, 0);
    constexpr l1_ptr<bfloat16_t, Major::K> l1b(BLOCK_N, BLOCK_K, l1a.offset(kNumL1Stages));
    constexpr l0a_ptr<bfloat16_t> l0a(MAD_M, MAD_K);
    constexpr l0b_ptr<bfloat16_t> l0b(MAD_N, MAD_K);
    constexpr l0c_ptr<float> l0c(MAD_M, MAD_N);

    static_assert(l1b.offset(kNumL1Stages) <= L1SizeBytes, "L1 overflow");
    static_assert(l0a.offset(kNumL0Stages) <= L0ASizeBytes, "L0A overflow");
    static_assert(l0b.offset(kNumL0Stages) <= L0BSizeBytes, "L0B overflow");
    static_assert(l0c.offset(num_mad_cd_stages) <= L0CSizeBytes, "L0C overflow");
    static_assert(BLOCK_K % MAD_K == 0, "BLOCK_K must be a multiple of MAD_K");
    static_assert(SHAPE_K % BLOCK_K == 0, "SHAPE_K must be a multiple of BLOCK_K");

    uint32_t m_block_idx, n_block_idx;
    Scheduler<GemmType::Normal, BLOCK_M, BLOCK_N, kNumCores> scheduler(core_id, shape_m, shape_n, nullptr, 0);

    set_flags<PIPE_MTE1, PIPE_MTE2, kNumL1Stages>();
    set_flags<PIPE_M, PIPE_MTE1, kNumL0Stages>();

    while (scheduler.get_next_block(m_block_idx, n_block_idx)) {
        const uint32_t m_idx = scheduler.get_global_m_idx(m_block_idx);
        const uint32_t n_idx = scheduler.get_global_n_idx(n_block_idx);
        const uint32_t num_k_blocks = ceil_div(shape_k, BLOCK_K);
        const uint32_t actual_m = scheduler.get_actual_m(m_block_idx);
        const uint32_t actual_n = scheduler.get_actual_n(n_block_idx);

        for (uint32_t k_blk_idx = 0, s = 0; k_blk_idx < num_k_blocks; k_blk_idx++, s = s == kNumL1Stages - 1 ? 0 : s + 1) {
            const uint32_t k_idx = k_blk_idx * BLOCK_K;
            const uint32_t actual_k = min(shape_k - k_idx, BLOCK_K);

            asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(s));
            copy_gm_to_l1(l1a[s], gm_a.index(m_idx, k_idx), actual_m, actual_k, kL2CtrlA);
            copy_gm_to_l1(l1b[s], gm_b.index(n_idx, k_idx), actual_n, actual_k, kL2CtrlB);
            asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(s));

            asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(s));
            for (uint32_t m_mad_idx = 0, s_cd = 0; m_mad_idx < actual_m; m_mad_idx += MAD_M) {
                for (uint32_t n_mad_idx = 0; n_mad_idx < actual_n; n_mad_idx += MAD_N, s_cd = s_cd == num_mad_cd_stages - 1 ? 0 : s_cd + 1) {
                    uint32_t eff_mad_m = min(actual_m - m_mad_idx, MAD_M);
                    uint32_t eff_mad_n = min(actual_n - n_mad_idx, MAD_N);
                    auto l0c_tile = l0c[s_cd].as_mad_aligned(eff_mad_m, eff_mad_n);

                    for (uint32_t k_mad_idx = 0, s_ab = 0; k_mad_idx < actual_k; k_mad_idx += MAD_K, s_ab = s_ab == kNumL0Stages - 1 ? 0 : s_ab + 1) {
                        bool is_first = k_blk_idx == 0 && k_mad_idx == 0;
                        bool is_last = k_blk_idx == num_k_blocks - 1 && k_mad_idx + MAD_K >= actual_k;
                        uint32_t eff_mad_k = min(actual_k - k_mad_idx, MAD_K);
                        auto l0a_tile = l0a[s_ab].as_mad_aligned(eff_mad_m, eff_mad_k);
                        auto l0b_tile = l0b[s_ab].as_mad_aligned(eff_mad_n, eff_mad_k);

                        asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(s_ab));
                        copy_l1_to_l0a(l0a_tile, l1a[s], m_mad_idx, k_mad_idx);
                        copy_l1_to_l0b(l0b_tile, l1b[s], n_mad_idx, k_mad_idx);
                        asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>(s_ab));

                        asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(s_ab));
                        mad(l0c_tile, l0a_tile, l0b_tile, eff_mad_m, eff_mad_n, eff_mad_k,
                            is_last ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP, is_first);
                        asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(s_ab));
                    }

                    if (k_blk_idx == num_k_blocks - 1) {
                        const auto d = gm_d.batch(0).group(0, shape_m, shape_n);
                        copy_l0c_to_gm(d.index(m_idx + m_mad_idx, n_idx + n_mad_idx).ptr(),
                                       l0c_tile, eff_mad_m, eff_mad_n, d.stride_outer, kL2CtrlStoreCd);
                    }
                }
            }
            asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(s));
        }
    }
    // PyPTO reuses the same persistent cores for the next kernel. Drain/reset the two flag sets before
    // returning; otherwise their residual state can poison the following mixed sparse-score task.
    wait_flags<PIPE_MTE1, PIPE_MTE2, kNumL1Stages>();
    wait_flags<PIPE_M, PIPE_MTE1, kNumL0Stages>();
}

} // namespace deep_gemm

using namespace pto;

namespace {
template <typename T, int C>
using Vec = Tile<TileType::Vec, T, 1, C>;
template <typename T, int C>
using Batch = Tile<TileType::Vec, T, 8, C>;
template <typename T, int C>
using GM = GlobalTensor<T, TileShape2D<T, 1, C>, BaseShape2D<T, 1, C>>;

template <typename T>
__aicore__ inline __gm__ T* data(__gm__ int64_t* args, int index) {
    auto tensor = reinterpret_cast<__gm__ Tensor*>(args[index]);
    return reinterpret_cast<__gm__ T*>(tensor->buffer.addr) + tensor->start_offset;
}

#if defined(__DAV_CUBE__)
constexpr uint32_t kProjectionCores = 16;

// ---------------- projection (cube) ----------------
template <uint32_t N, uint32_t K>
__aicore__ inline void project(__gm__ int64_t* args) {
    // BLOCK 64 x N x 256, MAD 64 x N x 128 (L0B: N x 128 x 2 B x 2 stages <= 64 KB), 4 L1 / 2 L0 stages.
    const deep_gemm::gm_ptr<bfloat16_t, deep_gemm::Major::K> a(K, reinterpret_cast<uintptr_t>(data<bfloat16_t>(args, 0)));
    const deep_gemm::gm_ptr<bfloat16_t, deep_gemm::Major::K> b(K, reinterpret_cast<uintptr_t>(data<bfloat16_t>(args, 1)));
    const deep_gemm::gm_ptr<bfloat16_t, deep_gemm::Major::K> d(N, reinterpret_cast<uintptr_t>(data<bfloat16_t>(args, 5)));
    deep_gemm::bf16_gemm_nt_direct_entry<N, K, 64, N, 256, 64, N, 128, 4, 2, kProjectionCores>(
        a, b, d, static_cast<uint32_t>(args[7]), static_cast<uint32_t>(get_block_idx(args)));
}
#endif  // __DAV_CUBE__

// ---------------- Q postprocess (vector) ----------------
#if defined(__DAV_VEC__)

// Share a token's rotary coefficients across a contiguous group of heads. Each
// half-head produces two UE8M0 bytes and 32 bytes of packed E2M1 data.
__tf__ __aicore__ inline void quantize_query_heads(
    __ubuf__ bfloat16_t* src, __ubuf__ float* cosine, __ubuf__ float* sine,
    __ubuf__ uint8_t* dst, __ubuf__ int32_t* scales, uint16_t heads, bool dense) {
    __VEC_SCOPE__ {
        const auto full = pset_b32(PAT_ALL);
        uint32_t half_count = 32, input_count = 64;
        const auto lower = plt_b32(half_count, POST_UPDATE);
        const auto input_b16 = plt_b16(input_count, POST_UPDATE);
        MaskReg upper;
        pnot(upper, lower, full);
        RegTensor<float> cosv, sinv;
        vlds(cosv, cosine, 0, NORM);
        vlds(sinv, sine, 0, NORM);
        for (uint16_t head = 0; head < heads; ++head) {
            #pragma unroll
            for (uint16_t segment = 0; segment < 2; ++segment) {
                RegTensor<bfloat16_t> bf, rounded, discard;
                RegTensor<float> values;
                vlds(bf, src, head * 128 + segment * 64, UNPK_B16);
                vcvt(values, bf, full, PART_EVEN);
                if (segment == 1) {
                    RegTensor<float> even, odd, a, b, real, imag, unused;
                    vdintlv(even, odd, values, values);
                    vmul(a, even, cosv, lower, MODE_ZEROING);
                    vmul(b, odd, sinv, lower, MODE_ZEROING);
                    vsub(real, a, b, lower, MODE_ZEROING);
                    vmul(a, even, sinv, lower, MODE_ZEROING);
                    vmul(b, odd, cosv, lower, MODE_ZEROING);
                    vadd(imag, a, b, lower, MODE_ZEROING);
                    vintlv(values, unused, real, imag);
                    vcvt(bf, values, full, ROUND_R, RS_DISABLE, PART_EVEN);
                    vcvt(values, bf, full, PART_EVEN);
                }
                RegTensor<float> magnitude, lo, hi, maximum, inverse;
                RegTensor<int32_t> exponent, bits, inverse_exponent, second;
                vabs(magnitude, values, full);
                vcmax(lo, magnitude, lower);
                vcmax(hi, magnitude, upper);
                vdup(lo, lo, full, POS_LOWEST, MODE_ZEROING);
                vdup(hi, hi, full, POS_LOWEST, MODE_ZEROING);
                vsel(maximum, lo, hi, lower);
                vmaxs(maximum, maximum, 7.052966104933725e-38f, full, MODE_ZEROING);
                vmuls(maximum, maximum, 1.0f / 6.0f, full, MODE_ZEROING);
                vadds(bits, reinterpret_cast<RegTensor<int32_t>&>(maximum), 8388607, full, MODE_ZEROING);
                vshrs(exponent, bits, 23, full, MODE_ZEROING);
                vdup(inverse_exponent, 254, full, MODE_ZEROING);
                vsub(inverse_exponent, inverse_exponent, exponent, full, MODE_ZEROING);
                vshls(reinterpret_cast<RegTensor<int32_t>&>(inverse), inverse_exponent, 23, full, MODE_ZEROING);
                vmul(values, values, inverse, full, MODE_ZEROING);
                vcvt(bf, values, full, ROUND_R, RS_DISABLE, PART_EVEN);
                vdintlv(rounded, discard, bf, bf);
                vector_f4e2m1x2 fp4;
                vcvt(fp4, rounded, input_b16, ROUND_R, PART_P0);
                vsts(reinterpret_cast<RegTensor<uint8_t>&>(fp4), dst, head * 64 + segment * 32, PK4_B32, input_b16);
                // Dense has two scale planes; sparse keeps all four UE8M0 bytes of a head together.
                const uint32_t pair = dense ? segment * 32 + head * 2 : head * 4 + segment * 2;
                vdup(second, exponent, full, POS_HIGHEST, MODE_ZEROING);
                vsts(exponent, scales, pair, ONEPT_B32, full);
                vsts(second, scales, pair + 1, ONEPT_B32, full);
            }
        }
    }
}

__aicore__ inline void publish_query(__gm__ int64_t* args) {
    const int tokens = args[7], workers = get_block_num(args);
    const int heads = tokens >= 32 ? 16 : tokens >= 16 ? 8 : tokens >= 8 ? 4 : tokens >= 4 ? 2 : 1;
    const int groups = 32 / heads;
    auto sf = reinterpret_cast<__gm__ Tensor*>(args[6]);
    const bool dense = sf->shapes[1] == 2;
    // Separate input and output credits let the next load overlap FP4 cast and writeback.
    __ubuf__ bfloat16_t inputs[2][16 * 128];
    __ubuf__ float cosines[2][64], sines[2][64];
    __ubuf__ uint8_t payloads[2][16 * 64], scale_bytes[2][64];
    __ubuf__ int32_t exponents[64];
    for (int slot = 0; slot < 2; ++slot) {
        set_flag(PIPE_V, PIPE_MTE2, event_t(slot));
        set_flag(PIPE_MTE3, PIPE_V, event_t(slot));
    }
    int iteration = 0;
    for (int work = get_block_idx(args); work < tokens * groups; work += workers) {
        const int slot = iteration++ & 1;
        event_t ready = event_t(slot);
        auto src = inputs[slot];
        auto cosine = cosines[slot];
        auto sine = sines[slot];
        auto packed = payloads[slot];
        auto codes = scale_bytes[slot];
        wait_flag(PIPE_V, PIPE_MTE2, ready);
        const int token = work / groups, head = work % groups * heads;
        deep_gemm::copy_gm_to_ub(src, data<bfloat16_t>(args, 0) + token * args[8] + head * 128, 1, heads * 128, 0);
        deep_gemm::copy_gm_to_ub(cosine, data<float>(args, 1) + token * 32, 1, 32, 0);
        deep_gemm::copy_gm_to_ub(sine, data<float>(args, 2) + token * 32, 1, 32, 0);
        set_flag(PIPE_MTE2, PIPE_V, ready);
        wait_flag(PIPE_MTE2, PIPE_V, ready);
        wait_flag(PIPE_MTE3, PIPE_V, ready);
        quantize_query_heads(src, cosine, sine, packed, exponents, heads, dense);
        set_flag(PIPE_V, PIPE_MTE2, ready);
        Vec<int32_t, 64> exp;
        Vec<uint8_t, 64> bytes;
        TASSIGN(exp, reinterpret_cast<uintptr_t>(exponents));
        TASSIGN(bytes, reinterpret_cast<uintptr_t>(codes));
        TCVT(bytes, exp, RoundMode::CAST_RINT);
        set_flag(PIPE_V, PIPE_MTE3, ready);
        wait_flag(PIPE_V, PIPE_MTE3, ready);
        const int row = token * 32 + head;
        deep_gemm::copy_ub_to_gm(data<uint8_t>(args, 5) + row * 64, packed, 1, heads * 64, 0);
        // One AIV owns both half-heads, including the full sparse scale row.
        for (int pair = 0; pair < (dense ? 2 : 1); ++pair) {
            const auto offset = indexer_metadata::scale_pair_byte_offset(sf, row, pair, tokens * 32);
            deep_gemm::copy_ub_to_gm(data<uint8_t>(args, 6) + offset, codes + pair * 32, 1, heads * (dense ? 2 : 4), 0);
        }
        set_flag(PIPE_MTE3, PIPE_V, ready);
    }
    for (int slot = 0; slot < 2; ++slot) {
        wait_flag(PIPE_V, PIPE_MTE2, event_t(slot));
        wait_flag(PIPE_MTE3, PIPE_V, event_t(slot));
    }
}
#endif

// ---------------- K publish (vector) ----------------
#if defined(__DAV_VEC__)
__tf__ __aicore__ inline void postprocess(
    Batch<uint8_t, 64>::TileDType __out__ packed,
    Batch<uint8_t, 32>::TileDType __out__ scales,
    Batch<bfloat16_t, 128>::TileDType __in__ raw,
    Vec<bfloat16_t, 128>::TileDType __in__ weight,
    Batch<float, 32>::TileDType __in__ cosine,
    Batch<float, 32>::TileDType __in__ sine, uint16_t rows) {
    auto src = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(raw);
    auto dst = (__ubuf__ uint8_t*)__cce_get_tile_ptr(packed);
    auto exp = (__ubuf__ uint8_t*)__cce_get_tile_ptr(scales);
    auto gamma = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(weight);
    auto cp = (__ubuf__ float*)__cce_get_tile_ptr(cosine);
    auto sp = (__ubuf__ float*)__cce_get_tile_ptr(sine);
#if defined(__CPU_SIM)
    for (int head = 0; head < rows; ++head) {
        float values[128];
        float partial[2][64];
        for (int half = 0; half < 2; ++half) {
            for (int lane = 0; lane < 64; ++lane) {
                float value = static_cast<float>(src[head * 128 + half * 64 + lane]);
                partial[half][lane] = value * value;
            }
            for (int width = 64; width > 1; width /= 2) {
                for (int lane = 0; lane < width / 2; ++lane)
                    partial[half][lane] = partial[half][lane * 2] + partial[half][lane * 2 + 1];
            }
        }
        float square = partial[0][0] + partial[1][0];
        float inv = 1.0f / std::sqrt(square / 128.0f + 1.0e-6f);
        for (int lane = 0; lane < 128; ++lane)
            values[lane] = static_cast<float>(static_cast<bfloat16_t>(
                static_cast<float>(src[head * 128 + lane]) * inv * static_cast<float>(gamma[lane])));
        for (int pair = 0; pair < 32; ++pair) {
            float even = values[64 + pair * 2];
            float odd = values[65 + pair * 2];
            values[64 + pair * 2] = static_cast<float>(static_cast<bfloat16_t>(even * cp[head * 32 + pair] - odd * sp[head * 32 + pair]));
            values[65 + pair * 2] = static_cast<float>(static_cast<bfloat16_t>(even * sp[head * 32 + pair] + odd * cp[head * 32 + pair]));
        }
        for (int group = 0; group < 4; ++group) {
            float maximum = 7.052966104933725e-38f;
            for (int lane = 0; lane < 32; ++lane) maximum = std::max(maximum, std::abs(values[group * 32 + lane]));
            int exponent = (std::bit_cast<int32_t>(maximum * (1.0f / 6.0f)) + 8388607) >> 23;
            exp[head * 32 + group] = exponent;
            float scale = std::bit_cast<float>(exponent << 23);
            for (int pair = 0; pair < 16; ++pair) {
                uint8_t packed_pair = 0;
                for (int half = 0; half < 2; ++half) {
                    float value = static_cast<float>(static_cast<bfloat16_t>(values[group * 32 + pair * 2 + half] / scale));
                    float magnitude = std::abs(value);
                    int code = (magnitude > 0.25f) + (magnitude >= 0.75f) + (magnitude > 1.25f) +
                               (magnitude >= 1.75f) + (magnitude > 2.5f) + (magnitude >= 3.5f) + (magnitude > 5.0f);
                    code |= (std::bit_cast<int32_t>(value) >> 28) & 8;
                    packed_pair |= code << (half * 4);
                }
                dst[head * 64 + group * 16 + pair] = packed_pair;
            }
        }
    }
#else
    __VEC_SCOPE__ {
        MaskReg full = pset_b32(PAT_ALL);
        uint32_t half_count = 32;
        MaskReg lower = plt_b32(half_count, POST_UPDATE);
        MaskReg upper;
        pnot(upper, lower, full);
        RegTensor<float> cosv, sinv, gamma0, gamma1;
        RegTensor<bfloat16_t> gamma_bf;
        vlds(gamma_bf, gamma, 0, UNPK_B16);
        vcvt(gamma0, gamma_bf, full, PART_EVEN);
        vlds(gamma_bf, gamma, 64, UNPK_B16);
        vcvt(gamma1, gamma_bf, full, PART_EVEN);
        for (uint16_t head = 0; head < rows; ++head) {
            RegTensor<bfloat16_t> source_bf;
            RegTensor<float> source0, source1, square0, square1, inverse, one;
            vlds(source_bf, src, head * 128, UNPK_B16);
            vcvt(source0, source_bf, full, PART_EVEN);
            vlds(source_bf, src, head * 128 + 64, UNPK_B16);
            vcvt(source1, source_bf, full, PART_EVEN);
            vmul(square0, source0, source0, full, MODE_ZEROING);
            vmul(square1, source1, source1, full, MODE_ZEROING);
            vcadd(square0, square0, full, MODE_ZEROING);
            vcadd(square1, square1, full, MODE_ZEROING);
            vadd(inverse, square0, square1, full, MODE_ZEROING);
            vmuls(inverse, inverse, 1.0f / 128.0f, full, MODE_ZEROING);
            vadds(inverse, inverse, 1.0e-6f, full, MODE_ZEROING);
            vsqrt(inverse, inverse, full, MODE_ZEROING);
            vdup(one, 1.0f, full, MODE_ZEROING);
            vdiv(inverse, one, inverse, full, MODE_ZEROING);
            vdup(inverse, inverse, full, POS_LOWEST, MODE_ZEROING);
            RegTensor<int32_t> scale_bytes;
            vlds(cosv, cp, head * 32, NORM);
            vlds(sinv, sp, head * 32, NORM);
            for (uint16_t segment = 0; segment < 2; ++segment) {
                RegTensor<bfloat16_t> bf;
                RegTensor<float> values;
                if (segment == 0) {
                    vmul(values, source0, inverse, full, MODE_ZEROING);
                    vmul(values, values, gamma0, full, MODE_ZEROING);
                } else {
                    vmul(values, source1, inverse, full, MODE_ZEROING);
                    vmul(values, values, gamma1, full, MODE_ZEROING);
                }
                // Preserve the RMSNorm BF16 boundary before the rotary arithmetic.
                vcvt(bf, values, full, ROUND_R, RS_DISABLE, PART_EVEN);
                vcvt(values, bf, full, PART_EVEN);
                if (segment == 1) {
                    RegTensor<float> even, odd, a, b, real, imag, unused;
                    vdintlv(even, odd, values, values);
                    vmul(a, even, cosv, lower, MODE_ZEROING);
                    vmul(b, odd, sinv, lower, MODE_ZEROING);
                    vsub(real, a, b, lower);
                    vmul(a, even, sinv, lower, MODE_ZEROING);
                    vmul(b, odd, cosv, lower, MODE_ZEROING);
                    vadd(imag, a, b, lower, MODE_ZEROING);
                    vintlv(values, unused, real, imag);
                    vcvt(bf, values, full, ROUND_R, RS_DISABLE, PART_EVEN);
                    vcvt(values, bf, full, PART_EVEN);
                }
                RegTensor<float> magnitude, lo, hi, maximum, scale, normalized;
                vabs(magnitude, values, full);
                vcmax(lo, magnitude, lower);
                vcmax(hi, magnitude, upper);
                vdup(lo, lo, full, POS_LOWEST, MODE_ZEROING);
                vdup(hi, hi, full, POS_LOWEST, MODE_ZEROING);
                vsel(maximum, lo, hi, lower);
                vmaxs(maximum, maximum, 7.052966104933725e-38f, full, MODE_ZEROING);
                vmuls(maximum, maximum, 1.0f / 6.0f, full, MODE_ZEROING);
                RegTensor<int32_t> exponent, bits;
                vadds(bits, (RegTensor<int32_t>&)maximum, 8388607, full, MODE_ZEROING);
                vshrs(exponent, bits, 23, full, MODE_ZEROING);
                vshls((RegTensor<int32_t>&)scale, exponent, 23, full, MODE_ZEROING);
                vdiv(normalized, values, scale, full, MODE_ZEROING);
                vcvt(bf, normalized, full, ROUND_R, RS_DISABLE, PART_EVEN);
                vcvt(normalized, bf, full, PART_EVEN);
                vabs(magnitude, normalized, full);
                RegTensor<int32_t> codes, level, sign, sign_mask;
                vdup(codes, 0, full, MODE_ZEROING);
                MaskReg selected;
                vcmps_gt(selected, magnitude, 0.25f, full);
                vdup(level, 1, full, MODE_ZEROING);
                vsel(codes, level, codes, selected);
                vcmps_ge(selected, magnitude, 0.75f, full);
                vdup(level, 2, full, MODE_ZEROING);
                vsel(codes, level, codes, selected);
                vcmps_gt(selected, magnitude, 1.25f, full);
                vdup(level, 3, full, MODE_ZEROING);
                vsel(codes, level, codes, selected);
                vcmps_ge(selected, magnitude, 1.75f, full);
                vdup(level, 4, full, MODE_ZEROING);
                vsel(codes, level, codes, selected);
                vcmps_gt(selected, magnitude, 2.5f, full);
                vdup(level, 5, full, MODE_ZEROING);
                vsel(codes, level, codes, selected);
                vcmps_ge(selected, magnitude, 3.5f, full);
                vdup(level, 6, full, MODE_ZEROING);
                vsel(codes, level, codes, selected);
                vcmps_gt(selected, magnitude, 5.0f, full);
                vdup(level, 7, full, MODE_ZEROING);
                vsel(codes, level, codes, selected);
                vshrs(sign, (RegTensor<int32_t>&)normalized, 28, full, MODE_ZEROING);
                vdup(sign_mask, 8, full, MODE_ZEROING);
                vand(sign, sign, sign_mask, full, MODE_ZEROING);
                vor(codes, codes, sign, full, MODE_ZEROING);
                RegTensor<int32_t> even, odd, bytes;
                vdintlv(even, odd, codes, codes);
                vshls(odd, odd, 4, lower, MODE_ZEROING);
                vor(bytes, even, odd, lower, MODE_ZEROING);
                vsts(bytes, (__ubuf__ int32_t*)(dst + head * 64 + segment * 32), 0, PK4_B32, lower);
                RegTensor<int32_t> first, second, pair;
                vdup(first, exponent, full, POS_LOWEST, MODE_ZEROING);
                vdup(second, exponent, full, POS_HIGHEST, MODE_ZEROING);
                vshls(second, second, 8, full, MODE_ZEROING);
                vor(pair, first, second, full, MODE_ZEROING);
                if (segment == 0) {
                    vadds(scale_bytes, pair, 0, full, MODE_ZEROING);
                } else {
                    vshls(pair, pair, 16, full, MODE_ZEROING);
                    vor(scale_bytes, scale_bytes, pair, full, MODE_ZEROING);
                    vsts(scale_bytes, (__ubuf__ int32_t*)(exp + head * 32), 0, ONEPT_B32, full);
                }
            }
        }
    }
#endif
}

__aicore__ inline void flush_rows(__gm__ int64_t* args, int rows, Vec<int64_t, 8>& targets) {
    Batch<bfloat16_t, 128> input;
    Batch<float, 32> cosine, sine;
    Batch<uint8_t, 64> packed;
    Batch<uint8_t, 32> scales;
    Vec<bfloat16_t, 128> weight;
    TASSIGN(input, 0);
    TASSIGN(cosine, 2048);
    TASSIGN(sine, 3072);
    TASSIGN(packed, 4096);
    TASSIGN(scales, 4608);
    TASSIGN(weight, 4864);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    postprocess(packed.data(), scales.data(), input.data(), weight.data(), cosine.data(), sine.data(), rows);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    const int64_t page_rows = args[8];
    auto cache = data<uint8_t>(args, 5);
    for (int row = 0; row < rows;) {
        const int64_t slot = targets.GetValue(row);
        const auto offsets = indexer_metadata::index_row(slot, page_rows);
        // Never span a page or reorder duplicate slots. Each scale word is
        // produced in its own 32-byte UB row; pack those rows on the DMA.
        const int64_t remaining = page_rows - slot % page_rows;
        int run = 1;
        while (row + run < rows && run < remaining && targets.GetValue(row + run) == slot + run)
            ++run;
        deep_gemm::copy_ub_to_gm(cache + offsets.payload, packed.data() + row * 64, 1, run * 64, 0);
        asc_copy_ub2gm_align(cache + offsets.scale, scales.data() + row * 32, run, 4,
                             asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 4, 32);
        pipe_barrier(PIPE_MTE3);
        row += run;
    }
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
}
#endif

}  // namespace

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
    const int32_t stage = static_cast<int32_t>(args[9]);
    if (stage <= 1) {
        asc_init();
#if defined(__DAV_CUBE__)
        if (stage == 0) {
            project<128, 512>(args);
        } else {
            project<32, 5120>(args);
        }
#endif
        // The AIV side has no work: the direct-store GEMM writes D from the cube.
        asc_sync_pipe(PIPE_ALL);
    }
#if defined(__DAV_VEC__)
    else if (stage == 2) {
        set_atomic_none();
        set_mask_norm();
        set_vector_mask(-1, -1);

        publish_query(args);
    } else if (stage == 3) {
        Tile<TileType::Vec, int64_t, 1, 32, BLayout::RowMajor, 1, DYNAMIC> slots(32);
        Vec<int64_t, 8> targets;
        Vec<bfloat16_t, 128> weight;
        TASSIGN(slots, 5120);
        TASSIGN(targets, 5376);
        TASSIGN(weight, 4864);
        GM<bfloat16_t, 128> weight_gm(data<bfloat16_t>(args, 1));
        TLOAD(weight, weight_gm);
        int tokens = args[7];
        int page_rows = args[8];
        int worker = get_block_idx(args);
        int workers = get_block_num(args);
        int pending = 0;
        for (int base = 0; base < tokens; base += 32) {
            int count = tokens - base < 32 ? tokens - base : 32;
            slots.SetValidCol(count);
            using SlotGM = GlobalTensor<int64_t, TileShape2D<int64_t, 1, DYNAMIC>, BaseShape2D<int64_t, 1, 32>>;
            SlotGM slot_gm(data<int64_t>(args, 4) + base, TileShape2D<int64_t, 1, DYNAMIC>(1, count));
            TLOAD(slots, slot_gm);
            set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
            for (int lane = 0; lane < count; ++lane) {
                int64_t slot = slots.GetValue(lane);
                if (slot < 0 || (slot / page_rows) % workers != worker) continue;
                targets.SetValue(pending, slot);
                Vec<bfloat16_t, 128> input;
                Vec<float, 32> cosine, sine;
                TASSIGN(input, pending * 256);
                TASSIGN(cosine, 2048 + pending * 128);
                TASSIGN(sine, 3072 + pending * 128);
                GM<bfloat16_t, 128> input_gm(data<bfloat16_t>(args, 0) + (int64_t)(base + lane) * 128);
                GM<float, 32> cos_gm(data<float>(args, 2) + (int64_t)(base + lane) * 32);
                GM<float, 32> sin_gm(data<float>(args, 3) + (int64_t)(base + lane) * 32);
                TLOAD(input, input_gm);
                TLOAD(cosine, cos_gm);
                TLOAD(sine, sin_gm);
                if (++pending == 8) {
                    flush_rows(args, pending, targets);
                    pending = 0;
                }
            }
        }
        if (pending > 0) flush_rows(args, pending, targets);
        pipe_barrier(PIPE_ALL);
    }
#endif
}
#endif

// Construct the paged and gathered MQA schedules.
#if defined(INDEXER_METADATA)
namespace deep_gemm {

inline constexpr uint32_t kNumPagedMQAMetadataThreads = 256;
inline constexpr uint32_t kPagedMQAWarpSize = 32;
inline constexpr uint32_t kNumPagedMQAMetadataWarps = kNumPagedMQAMetadataThreads / kPagedMQAWarpSize;

__simt_callee__ __aicore__ inline uint32_t paged_mqa_thread_exclusive_sum(
    uint32_t value, uint32_t lane_idx, uint32_t warp_idx,
    __ubuf__ uint32_t* warp_sums
) {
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
    return warp_offset + (lane_idx == 0 ? 0 : asc_shfl_up(lane_prefix, 1));
}

__simt_callee__ __aicore__ inline void paged_mqa_prefix_scan(
    uint32_t num_items, __ubuf__ uint32_t* prefix, __ubuf__ uint32_t* warp_sums
) {
    const uint32_t thread_idx = threadIdx.x;
    const uint32_t lane_idx = thread_idx % kPagedMQAWarpSize;
    const uint32_t warp_idx = thread_idx / kPagedMQAWarpSize;

    // Keep adjacent threads' chunks on different UB banks by using an odd lane stride.
    const uint32_t num_items_per_thread = ceil_div(num_items, kNumPagedMQAMetadataThreads) | 1u;
    const uint32_t item_begin_idx = min(thread_idx * num_items_per_thread, num_items);
    const uint32_t item_end_idx = min(item_begin_idx + num_items_per_thread, num_items);

    uint32_t thread_sum = 0;
    for (uint32_t item_idx = item_begin_idx; item_idx < item_end_idx; ++ item_idx) {
        thread_sum += prefix[item_idx];
        prefix[item_idx] = thread_sum;
    }

    const uint32_t thread_offset = paged_mqa_thread_exclusive_sum(thread_sum, lane_idx, warp_idx, warp_sums);
    for (uint32_t item_idx = item_begin_idx; item_idx < item_end_idx; ++ item_idx)
        prefix[item_idx] += thread_offset;
    asc_syncthreads();
}

template <uint32_t SPLIT_KV, uint32_t kNumCores>
__simt_vf__ __aicore__ __launch_bounds__(kNumPagedMQAMetadataThreads) inline void paged_mqa_logits_metadata_vf(
    uint32_t num_q_tokens,
    __gm__ uint32_t* context_lens, __gm__ uint32_t* indices,
    __ubuf__ uint32_t* metadata_ub,
    __ubuf__ uint32_t* prefix, __ubuf__ uint32_t* request_starts,
    __ubuf__ uint32_t* warp_sums
) {
    static_assert(SPLIT_KV > 0 && SPLIT_KV % 16 == 0);
    const uint32_t thread_idx = threadIdx.x;
    if (thread_idx == 0)
        asc_dcci_entire(context_lens);
    asc_syncthreads();
    const uint32_t lane_idx = thread_idx % kPagedMQAWarpSize;
    const uint32_t warp_idx = thread_idx / kPagedMQAWarpSize;
    const uint32_t metadata_idx = thread_idx * 2;
    if (thread_idx <= kNumCores) {
        metadata_ub[metadata_idx] = num_q_tokens;
        metadata_ub[metadata_idx + 1] = 0;
    }

    const uint32_t num_q_tokens_per_thread = ceil_div(num_q_tokens, kNumPagedMQAMetadataThreads);
    const uint32_t q_token_begin_idx = min(thread_idx * num_q_tokens_per_thread, num_q_tokens);
    const uint32_t q_token_end_idx = min(q_token_begin_idx + num_q_tokens_per_thread, num_q_tokens);
    uint32_t num_request_starts = 0;
    for (uint32_t q_token_idx = q_token_begin_idx; q_token_idx < q_token_end_idx; ++ q_token_idx) {
        const bool is_request_start = q_token_idx == 0 || indices[q_token_idx] != indices[q_token_idx - 1];
        prefix[q_token_idx] = is_request_start;
        num_request_starts += is_request_start;
    }
    uint32_t request_idx = paged_mqa_thread_exclusive_sum(num_request_starts, lane_idx, warp_idx, warp_sums);
    const uint32_t num_requests = warp_sums[kNumPagedMQAMetadataWarps - 1];
    for (uint32_t q_token_idx = q_token_begin_idx; q_token_idx < q_token_end_idx; ++ q_token_idx) {
        if (prefix[q_token_idx])
            request_starts[request_idx++] = q_token_idx;
    }
    asc_syncthreads();
    for (uint32_t request_idx = thread_idx; request_idx < num_requests; request_idx += kNumPagedMQAMetadataThreads) {
        const uint32_t q_token_start = request_starts[request_idx];
        const uint32_t q_token_end = request_idx + 1 < num_requests ? request_starts[request_idx + 1] : num_q_tokens;
        const uint32_t num_q_tokens_in_request = q_token_end - q_token_start;
        const uint32_t context_len = mqa_request_context_len(q_token_start, num_q_tokens_in_request, context_lens);

        // Bound short requests by KV transfer cost and scale larger requests by FIX output rows.
        prefix[request_idx] = ceil_div(context_len, 16u) * max(num_q_tokens_in_request, 3u);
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
        const uint32_t context_len = mqa_request_context_len(q_token_start, num_q_tokens_in_request, context_lens);
        const uint32_t split_cost = (SPLIT_KV / 16) * max(num_q_tokens_in_request, 3u);

        // Each boundary is (request Q token index, KV token offset).
        metadata_ub[metadata_idx] = q_token_start;
        metadata_ub[metadata_idx + 1] = min((target_cost - previous_cost) / split_cost,
                                            ceil_div(context_len, SPLIT_KV) - 1) * SPLIT_KV;
    }
    asc_syncthreads();
}

template <uint32_t SPLIT_KV, uint32_t kNumCores>
__aicore__ inline void paged_mqa_logits_metadata_simt_impl(
    uint32_t num_q_tokens, __gm__ uint32_t* context_lens,
    __gm__ uint32_t* indices, __gm__ uint32_t* metadata, uint32_t core_id
) {
    static_assert(kNumCores > 0 && kNumCores < kNumPagedMQAMetadataThreads);
    if (core_id != 0)
        return;

    auto prefix = reinterpret_cast<__ubuf__ uint32_t*>(0);
    auto request_starts = prefix + num_q_tokens;
    auto warp_sums = request_starts + num_q_tokens;
    const uint32_t request_arrays_bytes = 2 * num_q_tokens * sizeof(uint32_t);
    const uint32_t metadata_offset_bytes = aligned(request_arrays_bytes + kNumPagedMQAMetadataWarps * sizeof(uint32_t), 32u);
    auto metadata_ub = reinterpret_cast<__ubuf__ uint32_t*>(metadata_offset_bytes);
    asc_sync_pipe(PIPE_ALL);
    asc_vf_call<paged_mqa_logits_metadata_vf<SPLIT_KV, kNumCores>>(
        cce::dim3(kNumPagedMQAMetadataThreads), num_q_tokens, context_lens, indices, metadata_ub, prefix,
        request_starts, warp_sums);
    asc_sync_pipe(PIPE_ALL);
    asc_copy_ub2gm_align(metadata, metadata_ub, 1, (kNumCores + 1) * 2 * sizeof(uint32_t),
                         asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 0, 0);
    asc_sync_pipe(PIPE_ALL);
}

} // namespace deep_gemm

namespace deep_gemm::sparse_mqa_logits_metadata {

// The context determines the used prefix; its block indices must be sorted, unique and in range.

using namespace layout::sparse_mqa_logits;

// Four queries contribute four bits per merged block. At the API limit the union
// occupies 8 KiB, also enough for the per-warp prefixes and the schedule scan.
constexpr uint32_t kMaxBlocksPerQuery = 4096;
constexpr uint32_t kSIMTBytes = kMaxBlocksPerQuery * kBlockQ / 2;
// Each 8-token block needs half a byte. Reuse the same bytes as words for counts.
constexpr uint32_t kSplitWords = (kSplitKV / 8) / 2 / sizeof(uint32_t);
static_assert(kBlockQ == 4 && kSplitWords >= kBlockQ);

struct QueryRow {
    __gm__ int32_t* ids;
    uint32_t offset;
    __simt_callee__ inline uint32_t operator[](uint32_t index) const {
        return static_cast<uint32_t>(ids[index]) * 8u + offset;
    }
};

__simt_callee__ inline uint32_t sparse_mqa_merge(
    const QueryRow* query_blocks, const uint32_t* num_blocks,
    __ubuf__ volatile uint8_t* ub_query_masks, __ubuf__ volatile uint32_t* ub_warp_sums,
    __gm__ uint32_t* physical_kv_token_starts
) {
    constexpr uint32_t kWarpSize = 32;
    constexpr uint32_t kNumWarps = kNumMetadataThreads / kWarpSize;
    const uint32_t lane_idx = threadIdx.x % kWarpSize, warp_idx = threadIdx.x / kWarpSize;
    uint32_t input_begins[kBlockQ], num_input_blocks;
    uint32_t merge_begin = sorted_union_partition<kBlockQ>(
        query_blocks, num_blocks, threadIdx.x, kNumMetadataThreads, input_begins, num_input_blocks);
    const uint32_t merge_end = (threadIdx.x + 1) * num_input_blocks / kNumMetadataThreads;
    uint32_t merged_base = 0, num_merged_kv_blocks = 0;
    uint32_t odd_first = 0, previous_mask = 0;
    #pragma unroll
    for (uint32_t pass_idx = 0; pass_idx < 2; ++ pass_idx) {
        uint32_t input_positions[kBlockQ];
        #pragma unroll
        for (uint32_t query_idx = 0; query_idx < kBlockQ; ++ query_idx)
            input_positions[query_idx] = input_begins[query_idx];
        uint32_t num_thread_blocks = 0, num_consumed_blocks = merge_begin;
        #pragma unroll
        for (uint32_t block_idx = 0; num_consumed_blocks < merge_end; ++ block_idx) {
            uint32_t query_positions[kBlockQ], token_start;
            const uint32_t query_mask = sorted_union_advance<kBlockQ>(
                query_blocks, num_blocks, input_positions, query_positions, token_start);
            num_consumed_blocks += __popc(query_mask);
            if (pass_idx) {
                physical_kv_token_starts[merged_base + block_idx] = token_start;
                const uint32_t pos = merged_base + block_idx;
                if (!(pos & 1u)) {
                    previous_mask = query_mask;
                    if (num_consumed_blocks >= merge_end)
                        ub_query_masks[pos / 2] = query_mask;
                } else if (block_idx) {
                    ub_query_masks[pos / 2] = previous_mask | (query_mask << 4);
                } else {
                    odd_first = query_mask;
                }
            }
            ++ num_thread_blocks;
        }
        if (!pass_idx) {
            const uint32_t block_prefix = warp_prefix_sum(num_thread_blocks, lane_idx);
            if (lane_idx == kWarpSize - 1)
                ub_warp_sums[warp_idx] = block_prefix;
            asc_syncthreads();
            const uint32_t num_warp_blocks = lane_idx < kNumWarps ? ub_warp_sums[lane_idx] : 0;
            merged_base = asc_reduce_add(lane_idx < warp_idx ? num_warp_blocks : 0) + block_prefix - num_thread_blocks;
            num_merged_kv_blocks = asc_reduce_add(num_warp_blocks);
            asc_syncthreads();
        }
    }
    // Staggered thread partitions share at most one byte at each boundary.
    asc_threadfence_block();
    asc_syncthreads();
    if (odd_first)
        ub_query_masks[merged_base / 2] = ub_query_masks[merged_base / 2] | (odd_first << 4);
    return num_merged_kv_blocks;
}

template <uint32_t kSparseBlockKV>
__simt_callee__ inline void sparse_mqa_kv_split_outputs(
    __ubuf__ volatile uint8_t* ub_query_masks, __ubuf__ volatile uint32_t* ub_split_counts,
    const uint32_t* num_blocks, uint32_t num_merged_kv_blocks, const uint32_t* tail,
    __gm__ QBlockSplitKVOutputInfo* kv_split_outputs
) {
    constexpr uint32_t kWarpSize = 32;
    constexpr uint32_t kNumWarps = kNumMetadataThreads / kWarpSize;
    constexpr uint32_t kBlocksPerSplitKV = kSplitKV / kSparseBlockKV;
    const uint32_t lane_idx = threadIdx.x % kWarpSize, warp_idx = threadIdx.x / kWarpSize;
    const uint32_t num_q_block_kv_splits = (num_merged_kv_blocks + kBlocksPerSplitKV - 1) / kBlocksPerSplitKV;
    for (uint32_t kv_split_idx = warp_idx; kv_split_idx < num_q_block_kv_splits; kv_split_idx += kNumWarps) {
        const uint32_t block_idx = kv_split_idx * kBlocksPerSplitKV + lane_idx;
        const uint32_t query_mask_lo = block_idx < num_merged_kv_blocks ? (ub_query_masks[block_idx / 2] >> ((block_idx & 1u) * 4)) & 15u : 0;
        const uint32_t query_mask_hi = block_idx + kWarpSize < num_merged_kv_blocks && lane_idx + kWarpSize < kBlocksPerSplitKV ? (ub_query_masks[(block_idx + kWarpSize) / 2] >> ((block_idx & 1u) * 4)) & 15u : 0;
        #pragma unroll
        for (uint32_t query_idx = 0; query_idx < kBlockQ; ++ query_idx) {
            const uint32_t mask_lo = asc_ballot(query_mask_lo & (1u << query_idx));
            const uint32_t mask_hi = asc_ballot(query_mask_hi & (1u << query_idx));
            if (lane_idx == 0) {
                ub_split_counts[kv_split_idx * kSplitWords + query_idx] = __popc(mask_lo) + __popc(mask_hi);
                kv_split_outputs[kv_split_idx].masks[query_idx].lo = mask_lo;
                kv_split_outputs[kv_split_idx].masks[query_idx].hi = mask_hi;
            }
        }
    }
    asc_threadfence_block();
    asc_syncthreads();
    // Each query scans its KV split counts in one warp.
    if (warp_idx < kBlockQ) {
        uint32_t block_offset = 0;
        for (uint32_t kv_split_begin = 0; kv_split_begin < num_q_block_kv_splits; kv_split_begin += kWarpSize) {
            const uint32_t kv_split_idx = kv_split_begin + lane_idx;
            const uint32_t num_selected_blocks = kv_split_idx < num_q_block_kv_splits ? ub_split_counts[kv_split_idx * kSplitWords + warp_idx] : 0;
            const uint32_t prefix = warp_prefix_sum(num_selected_blocks, lane_idx);
            if (kv_split_idx < num_q_block_kv_splits) {
                const uint32_t block_end = block_offset + prefix;
                const uint32_t output_begin = (block_end - num_selected_blocks) * kSparseBlockKV;
                const uint32_t num_tokens = num_selected_blocks * kSparseBlockKV -
                    (num_selected_blocks && block_end == num_blocks[warp_idx] ? kSparseBlockKV - tail[warp_idx] : 0);
                kv_split_outputs[kv_split_idx].output_ranges[warp_idx] = output_begin | num_tokens << 16;
            }
            block_offset += asc_shfl(prefix, kWarpSize - 1);
        }
    }
}

template <uint32_t kSparseBlockKV>
__simt_vf__ __aicore__ __launch_bounds__(kNumMetadataThreads) inline void sparse_mqa_logits_metadata_vf(
    __gm__ QBlockHeader* q_block_header, __gm__ uint32_t* physical_kv_token_starts,
    __gm__ QBlockSplitKVOutputInfo* kv_split_outputs, uint32_t num_max_sparse_blocks, __gm__ int32_t* indices,
    uint32_t num_q_block_queries, __ubuf__ volatile uint32_t* ub_workspace,
    __gm__ uint32_t* starts, __gm__ uint32_t* ends, uint32_t num_kv_tokens, bool first_group
) {
    static_assert(kSparseBlockKV == 8 && kSplitKV == 512 && kBlockQ == 4);
    auto ub_query_masks = reinterpret_cast<__ubuf__ volatile uint8_t*>(ub_workspace);
    // After reading both mask halves, each warp reuses its own split's storage for counts.
    auto ub_split_counts = ub_workspace;
    auto ub_warp_sums = ub_workspace;
    // A preceding mixed score can leave SIMT reads of this producer's input lines stale.
    // All groups on this producer read the same immutable inputs until the task ends.
    if (first_group) {
        if (threadIdx.x == 0)
            asc_dcci_entire(ends);
        asc_syncthreads();
    }
    QueryRow query_blocks[kBlockQ];
    uint32_t num_blocks[kBlockQ], tail[kBlockQ];
    #pragma unroll
    for (uint32_t i = 0; i < kBlockQ; ++i) {
        const uint32_t start = i < num_q_block_queries ? starts[i] : 0u;
        const uint32_t end = i < num_q_block_queries ? min(ends[i], num_kv_tokens) : 0u;
        query_blocks[i] = {indices + i * num_max_sparse_blocks, start % kSparseBlockKV};
        num_blocks[i] = start < end ? min((end - start + 7u) / 8u, num_max_sparse_blocks) : 0u;
        tail[i] = num_blocks[i] ? min(8u, end - query_blocks[i][num_blocks[i] - 1]) : 0u;
    }
    if (threadIdx.x == 0)
        q_block_header->num_q_block_queries = num_q_block_queries;
    for (uint32_t word_idx = threadIdx.x; word_idx < (num_q_block_queries - 1) * kQBlockHeaderWords; word_idx += kNumMetadataThreads)
        reinterpret_cast<__gm__ uint32_t*>(q_block_header + 1)[word_idx] = 0;
    if (!(num_blocks[0] | num_blocks[1] | num_blocks[2] | num_blocks[3])) {
        if (threadIdx.x == 0)
            q_block_header->num_merged_kv_blocks = 0;
        asc_threadfence();
        return;
    }
    asc_threadfence();
    asc_syncthreads();
    const uint32_t num_merged_kv_blocks = sparse_mqa_merge(query_blocks, num_blocks, ub_query_masks, ub_warp_sums, physical_kv_token_starts);
    asc_threadfence_block();
    asc_syncthreads();
    sparse_mqa_kv_split_outputs<kSparseBlockKV>(
        ub_query_masks, ub_split_counts, num_blocks, num_merged_kv_blocks,
        tail, kv_split_outputs);
    if (threadIdx.x == 0)
        q_block_header->num_merged_kv_blocks = num_merged_kv_blocks;
    asc_threadfence();
    asc_syncthreads();
}

template <uint32_t kSparseBlockKV>
__simt_vf__ __aicore__ __launch_bounds__(kNumMetadataThreads) inline void sparse_mqa_logits_schedule_vf(
    uint32_t core_idx, uint32_t num_q_tokens, __gm__ QBlockHeader* q_block_headers, __gm__ ScheduleBoundary* schedule,
    __ubuf__ volatile uint32_t* ub_warp_sums, uint32_t schedule_cores, uint32_t num_ai_cores
) {
    // Producers may have cached a neighbor's header before its final update.
    if (threadIdx.x == 0)
        asc_dcci_entire(q_block_headers);
    asc_syncthreads();
    constexpr uint32_t kWarpSize = 32;
    constexpr uint32_t kNumWarps = kNumMetadataThreads / kWarpSize;
    const uint32_t lane_idx = threadIdx.x % kWarpSize;
    const uint32_t warp_idx = threadIdx.x / kWarpSize;
    const uint32_t q_token_begin = static_cast<uint64_t>(num_q_tokens) * core_idx / schedule_cores;
    const uint32_t q_token_end = static_cast<uint64_t>(num_q_tokens) * (core_idx + 1) / schedule_cores;
    uint32_t total_work = 0, work_begin = 0;
    // Q tails issue M=32 directly; metadata packing does not change the MMA/FIX packet cost.
    // Reduce immutable headers once, without a barrier per chunk.
    if (schedule_cores > 1) {
        for (uint64_t query_idx = threadIdx.x; query_idx < num_q_tokens; query_idx += kNumMetadataThreads) {
            const uint32_t num_q_block_queries = q_block_headers[query_idx].num_q_block_queries;
            const uint32_t num_blocks = num_q_block_queries ? q_block_headers[query_idx].num_merged_kv_blocks : 0;
            const uint32_t work = num_q_block_queries + ceil_div(num_blocks * kSparseBlockKV, 128u) * (1 + ceil_div(num_q_block_queries, kNumQueriesPerMMA));
            total_work += work;
            work_begin += query_idx < q_token_begin ? work : 0;
        }
        total_work = asc_reduce_add(total_work);
        work_begin = asc_reduce_add(work_begin);
        if (lane_idx == 0) {
            ub_warp_sums[warp_idx] = total_work;
            ub_warp_sums[kNumWarps + warp_idx] = work_begin;
        }
        asc_threadfence_block();
        asc_syncthreads();
        total_work = asc_reduce_add(lane_idx < kNumWarps ? ub_warp_sums[lane_idx] : 0);
        work_begin = asc_reduce_add(lane_idx < kNumWarps ? ub_warp_sums[kNumWarps + lane_idx] : 0);
        asc_syncthreads();
    }
    // Keep each thread's contiguous chunk on different UB banks.
    constexpr uint32_t kNumPrefixItemsPerThread =
        ((kSIMTBytes / sizeof(uint32_t) - 2 * kNumWarps) / kNumMetadataThreads - 1) | 1u;
    auto ub_work_prefix = ub_warp_sums + 2 * kNumWarps;
    const uint32_t num_items_per_thread = schedule_cores == 1 ? 1 :
        min(ceil_div(q_token_end - q_token_begin, kNumMetadataThreads) | 1u, kNumPrefixItemsPerThread);
    uint32_t work_end = work_begin;
    for (uint32_t query_begin = q_token_begin; query_begin < q_token_end;) {
        const uint32_t num_items = min(kNumMetadataThreads * num_items_per_thread, q_token_end - query_begin);
        const uint32_t item_begin_idx = min(threadIdx.x * num_items_per_thread, num_items);
        const uint32_t item_end_idx = min(item_begin_idx + num_items_per_thread, num_items);
        uint32_t thread_work = 0;
        for (uint32_t item_idx = item_begin_idx; item_idx < item_end_idx; ++ item_idx) {
            const uint32_t num_q_block_queries = q_block_headers[query_begin + item_idx].num_q_block_queries;
            const uint32_t num_blocks = num_q_block_queries ? q_block_headers[query_begin + item_idx].num_merged_kv_blocks : 0;
            thread_work += num_q_block_queries + ceil_div(num_blocks * kSparseBlockKV, 128u) * (1 + ceil_div(num_q_block_queries, kNumQueriesPerMMA));
            if (schedule_cores > 1)
                ub_work_prefix[item_idx] = thread_work;
        }
        const uint32_t thread_prefix = warp_prefix_sum(thread_work, lane_idx);
        if (lane_idx == kWarpSize - 1)
            ub_warp_sums[warp_idx] = thread_prefix;
        asc_threadfence_block();
        asc_syncthreads();
        const uint32_t warp_work = lane_idx < kNumWarps ? ub_warp_sums[lane_idx] : 0;
        const uint32_t thread_offset = asc_reduce_add(lane_idx < warp_idx ? warp_work : 0) + thread_prefix - thread_work;
        const uint32_t chunk_begin = work_end;
        work_end += asc_reduce_add(warp_work);
        for (uint32_t item_idx = item_begin_idx; item_idx < item_end_idx; ++ item_idx) {
            const uint32_t work = (schedule_cores == 1 ? thread_work : ub_work_prefix[item_idx]) + chunk_begin + thread_offset;
            ub_work_prefix[item_idx] = work;
        }
        asc_threadfence_block();
        // Each thread owns boundaries inside its contiguous prefix range.
        const uint32_t thread_begin = chunk_begin + thread_offset;
        if (schedule_cores == 1)
            total_work = work_end;
        const uint32_t num_work_per_core = total_work / num_ai_cores;
        const uint32_t num_extra_work = total_work % num_ai_cores;
        const uint32_t extra_work_end = num_extra_work * (num_work_per_core + 1);
        uint32_t schedule_idx = thread_begin < extra_work_end ? ceil_div(thread_begin, num_work_per_core + 1) :
            num_extra_work + ceil_div(thread_begin - extra_work_end, max(num_work_per_core, 1u));
        for (; schedule_idx < num_ai_cores; ++ schedule_idx) {
            const uint32_t target_work = schedule_idx * num_work_per_core + min(schedule_idx, num_extra_work);
            if (target_work >= thread_begin + thread_work)
                break;
            uint32_t begin_idx = item_begin_idx, end_idx = item_end_idx;
            while (begin_idx < end_idx) {
                const uint32_t mid_idx = begin_idx + (end_idx - begin_idx) / 2;
                if (ub_work_prefix[mid_idx] <= target_work)
                    begin_idx = mid_idx + 1;
                else
                    end_idx = mid_idx;
            }
            const uint32_t num_q_block_queries = q_block_headers[query_begin + begin_idx].num_q_block_queries;
            const uint32_t previous = begin_idx > item_begin_idx ? ub_work_prefix[begin_idx - 1] : thread_begin;
            const uint32_t work_offset = target_work - previous;
            const uint32_t kv_split_work = kSplitKV / 128 * (1 + ceil_div(num_q_block_queries, kNumQueriesPerMMA));
            schedule[schedule_idx].query_begin = query_begin + begin_idx;
            schedule[schedule_idx].kv_split_begin = work_offset > num_q_block_queries ? (work_offset - num_q_block_queries) / kv_split_work : 0;
        }
        query_begin += num_items;
        if (schedule_cores > 1)
            if (query_begin < q_token_end)
                asc_syncthreads();
    }
    if (core_idx == 0 && threadIdx.x <= num_ai_cores) {
        const uint32_t target_work = threadIdx.x * (total_work / num_ai_cores) + min(threadIdx.x, total_work % num_ai_cores);
        if (target_work == total_work) {
            schedule[threadIdx.x].query_begin = num_q_tokens;
            schedule[threadIdx.x].kv_split_begin = 0;
        }
    }
}

template <uint32_t kSparseBlockKV>
__aicore__ inline void sparse_mqa_logits_metadata(
    __gm__ int32_t* sparse_kv_block_indices, __gm__ uint32_t* cu_seq_len_k_start, __gm__ uint32_t* cu_seq_len_k_end,
    uint32_t num_q_tokens, uint32_t num_kv_tokens, MetadataHeader layout, __gm__ uint32_t* metadata, uint32_t core_id,
    uint32_t metadata_cores, uint32_t schedule_cores, uint32_t num_ai_cores, uint32_t stage
) {
    asc_init();
    static_assert(kSparseBlockKV == 8);
    constexpr uint32_t kBlocksPerSplitKV = kSplitKV / kSparseBlockKV;
    auto* metadata_base = reinterpret_cast<__gm__ uint8_t*>(metadata);
    const auto q_block_headers = reinterpret_cast<__gm__ QBlockHeader*>(metadata_base + kMetadataAlignmentBytes);
    const auto physical_kv_token_starts = reinterpret_cast<__gm__ uint32_t*>(metadata_base + layout.physical_blocks_offset);
    const auto kv_split_outputs = reinterpret_cast<__gm__ QBlockSplitKVOutputInfo*>(metadata_base + layout.kv_split_outputs_offset);
    const auto schedule = reinterpret_cast<__gm__ ScheduleBoundary*>(metadata_base + layout.schedule_offset);
    const ub_ptr<uint32_t> ub_workspace(kSIMTBytes / sizeof(uint32_t), 1);
    // PyPTO joins all producers before launching only the schedule AIVs.
    if (stage != 0) {
        cce::async_invoke<sparse_mqa_logits_schedule_vf<kSparseBlockKV>>(
            cce::dim3(kNumMetadataThreads),
            core_id, num_q_tokens, q_block_headers, schedule, ub_workspace.ptr(), schedule_cores, num_ai_cores);
        asc_sync_pipe(PIPE_ALL);
        return;
    }
    if (core_id == 0) {
        const auto metadata_header = reinterpret_cast<__gm__ MetadataHeader*>(metadata);
        metadata_header->num_max_sparse_blocks = layout.num_max_sparse_blocks;
        metadata_header->physical_blocks_offset = layout.physical_blocks_offset;
        metadata_header->kv_split_outputs_offset = layout.kv_split_outputs_offset;
        metadata_header->schedule_offset = layout.schedule_offset;
        // Publish the scalar-written layout before other cores follow its offsets.
        dcci(metadata_header, cache_line_t::SINGLE_CACHE_LINE);
    }
    const uint32_t capacity = layout.num_max_sparse_blocks;
    const uint32_t q_token_begin = static_cast<uint64_t>(num_q_tokens) * core_id / metadata_cores;
    const uint32_t q_token_end = static_cast<uint64_t>(num_q_tokens) * (core_id + 1) / metadata_cores;
    const uint32_t q_block_begin = (q_token_begin + kBlockQ - 1) / kBlockQ * kBlockQ;
    for (uint32_t query_begin = q_block_begin; query_begin < q_token_end; query_begin += kBlockQ) {
        const uint32_t num_remaining_queries = num_q_tokens - query_begin;
        const uint32_t num_q_block_queries = num_remaining_queries < kBlockQ ? num_remaining_queries : kBlockQ;
        const auto indices = sparse_kv_block_indices + static_cast<uint64_t>(query_begin) * capacity;
        cce::async_invoke<sparse_mqa_logits_metadata_vf<kSparseBlockKV>>(
            cce::dim3(kNumMetadataThreads), q_block_headers + query_begin,
            physical_kv_token_starts + static_cast<uint64_t>(query_begin) * capacity,
            kv_split_outputs + static_cast<uint64_t>(query_begin) * ((capacity + kBlocksPerSplitKV - 1) / kBlocksPerSplitKV),
            capacity, indices, num_q_block_queries, ub_workspace.ptr(),
            cu_seq_len_k_start + query_begin, cu_seq_len_k_end + query_begin, num_kv_tokens, query_begin == q_block_begin);
    }
    // Complete the SIMT header and split writes before the task publishes its dependency.
    asc_sync_pipe(PIPE_ALL);
}

} // namespace deep_gemm::sparse_mqa_logits_metadata

namespace deep_gemm::paged_sparse_mqa_logits_metadata {

// The context determines the used prefix; its block indices must be sorted, unique and in range.

using namespace layout::paged_sparse_mqa_logits;

struct LocalHeader {
    uint32_t bucket_counts[kNumBuckets];
    uint32_t bucket_bases[kNumBuckets];
    uint32_t query_bases[kBlockQ][kNumBuckets];
    uint32_t kv_split_begin, kv_split_end;
};

// Estimate each original prepare range in one VF, before assigning the main core intervals.
template <uint32_t kCapacity, uint32_t kSparseBlockKV>
__simt_vf__ __launch_bounds__(32) inline void plan_range(
    __gm__ uint32_t* context_lens, __gm__ uint32_t* request_indices, __gm__ QBlockStats* q_block_stats, __gm__ uint64_t* range_cost,
    uint32_t query_begin, uint32_t query_end, uint32_t num_q_tokens,
    __gm__ int32_t* candidates, __gm__ uint32_t* compact_lens, uint32_t first
) {
    const uint32_t lane_idx = threadIdx.x;
    // Assign each row to its original range, independently of the aligned four-query work.
    // A full sorted pool only needs its last id; short pools have a negative suffix.
    for (uint32_t row = first + lane_idx; row < query_end; row += 32) {
        const auto* ids = candidates + static_cast<uint64_t>(row) * kCapacity;
        const uint32_t length = context_lens[row];
        uint32_t lo = 0, hi = kCapacity;
        if (static_cast<uint32_t>(ids[kCapacity - 1]) < ceil_div(length, kSparseBlockKV))
            lo = kCapacity;
        while (lo < hi) {
            const uint32_t mid = (lo + hi) / 2;
            if (static_cast<uint32_t>(ids[mid]) < ceil_div(length, kSparseBlockKV))
                lo = mid + 1;
            else
                hi = mid;
        }
        compact_lens[row] = lo ? (lo - 1) * kSparseBlockKV +
            min(kSparseBlockKV, length - static_cast<uint32_t>(ids[lo - 1]) * kSparseBlockKV) : 0;
    }
    uint64_t cost = 0;
    uint32_t request_begin = query_begin;
    for (uint32_t query_base = query_begin; query_base < query_end; query_base += 32) {
        const uint32_t query_idx = query_base + lane_idx;
        const bool is_valid_query = query_idx < query_end;
        uint32_t request_start = is_valid_query && (query_idx == query_begin || request_indices[query_idx] != request_indices[query_idx - 1]) ? query_idx : request_begin;
        for (uint32_t delta = 1; delta < 32; delta <<= 1) {
            const uint32_t previous = asc_shfl_up(request_start, delta);
            if (lane_idx >= delta)
                request_start = max(request_start, previous);
        }
        request_begin = asc_shfl(request_start, 31);
        if (is_valid_query && (query_idx - request_start) % kBlockQ == 0) {
            uint32_t num_q_block_queries = 1;
            while (num_q_block_queries < kBlockQ && query_idx + num_q_block_queries < num_q_tokens && request_indices[query_idx + num_q_block_queries] == request_indices[query_idx])
                ++ num_q_block_queries;
            uint32_t num_blocks[kBlockQ], num_total_blocks = 0, num_max_blocks = 0;
            #pragma unroll
            for (uint32_t query_offset = 0; query_offset < kBlockQ; ++ query_offset) {
                num_blocks[query_offset] = query_offset < num_q_block_queries ? min(kCapacity, (context_lens[query_idx + query_offset] + kSparseBlockKV - 1) / kSparseBlockKV) : 0;
                num_total_blocks += num_blocks[query_offset];
                num_max_blocks = max(num_max_blocks, num_blocks[query_offset]);
            }
            auto stats = q_block_stats + query_idx;
            stats->num_q_block_queries = num_q_block_queries;
            stats->packed_block_counts[0] = num_blocks[0] | num_blocks[1] << 16;
            stats->packed_block_counts[1] = num_blocks[2] | num_blocks[3] << 16;
            // C = B * (estimated union blocks + selected query blocks) + query startup.
            const uint32_t q_block_cost = num_total_blocks ? (num_max_blocks + num_total_blocks) * kSparseBlockKV + 4096 * num_q_block_queries : 0;
            stats->cost = q_block_cost;
            cost += q_block_cost;
        }
    }
    for (uint32_t delta = 16; delta; delta >>= 1)
        cost += asc_shfl(cost, lane_idx ^ delta);
    if (lane_idx == 0)
        *range_cost = cost;
    asc_threadfence();
}

// The dispatcher exposes 8 KiB to SIMT. Scan sorted GM rows twice instead of
// staging four rows and all merge records. Each column counts at most 8192 blocks.
constexpr uint32_t kThreads = 256;
struct Workspace {
    LocalHeader header;
    // A union member always belongs to at least one query; mask zero needs no histogram.
    alignas(64) uint16_t histogram[(kNumBuckets - 1) * kThreads];
    uint32_t warp_mismatch[kThreads / 32];
};
static_assert(sizeof(Workspace) <= 8192);

struct PrepareCursor {
    uint64_t total, prefix;
    uint32_t range;
};

// As in PR 2178, one warp finds the first intersecting range for both AIVs of a core.
// Read the two contiguous stripes directly, reusing histogram space until bucketing.
__simt_vf__ __launch_bounds__(32) inline void find_range(
    __gm__ uint64_t* costs, __ubuf__ volatile LocalHeader* header,
    __ubuf__ volatile PrepareCursor* cursor, uint32_t core
) {
    const uint32_t lane = threadIdx.x;
    // The task dependency orders producers, but the SIMT reader can retain
    // a previous dispatch's range costs at the same workspace address.
    if (lane == 0)
        asc_dcci_entire(costs);
    asc_syncthreads();
    const uint64_t a = costs[lane], b = costs[32 + lane];
    const uint64_t left = warp_prefix_sum(a, lane);
    const uint64_t right = asc_shfl(left, 31) + warp_prefix_sum(b, lane);
    const uint64_t total = asc_shfl(right, 31);
    const uint64_t target = (total * core + 31) / 32;
    if (lane == 0) {
        header->kv_split_begin = header->kv_split_end = 0;
        cursor->total = total;
        if (target == total) {
            cursor->prefix = total;
            cursor->range = 64;
        }
    }
    if (left - a <= target && target < left) {
        cursor->prefix = left - a;
        cursor->range = lane;
    }
    if (right - b <= target && target < right) {
        cursor->prefix = right - b;
        cursor->range = 32 + lane;
    }
}

// Equal lengths alone do not imply a shared pool. Check the complete rank-cut
// interval before treating its union as a single all-query bucket.
__simt_callee__ __aicore__ inline bool same_candidates(
    __gm__ uint32_t** rows, uint32_t* counts, uint32_t queries, __ubuf__ volatile uint32_t* warp_mismatch
) {
    if (queries == 1)
        return true;
    // A matching pair is common in shared pools. Reject the group if any row
    // differs at the midpoint, but never accept it without the full check below.
    const uint32_t mid = counts[0] / 2;
    for (uint32_t q = 1; q < queries; ++q)
        if (counts[q] != counts[0] || (counts[0] && rows[0][mid] != rows[q][mid]))
            return false;
    uint32_t mismatch = 0;
    for (uint32_t i = threadIdx.x; i < counts[0]; i += kThreads) {
        const uint32_t block = rows[0][i];
        for (uint32_t q = 1; q < queries; ++q)
            mismatch |= rows[q][i] ^ block;
    }
    const uint32_t mask = asc_ballot(mismatch != 0);
    if (threadIdx.x % 32 == 0)
        warp_mismatch[threadIdx.x / 32] = mask;
    asc_syncthreads();
    #pragma unroll
    for (uint32_t warp = 0; warp < kThreads / 32; ++warp)
        mismatch |= warp_mismatch[warp];
    return mismatch == 0;
}

template <uint32_t kSparseBlockKV, uint32_t kPageKV>
__simt_callee__ __aicore__ inline uint32_t physical_token(__gm__ int32_t* table, uint32_t block) {
    constexpr uint32_t kBlocksPerPage = kPageKV / kSparseBlockKV;
    return static_cast<uint32_t>(table[block / kBlocksPerPage]) * kPageKV + block % kBlocksPerPage * kSparseBlockKV;
}

template <uint32_t kSparseBlockKV, uint32_t kPageKV>
__simt_callee__ __aicore__ inline void bucket_q_block_interval(
    __gm__ uint32_t** rows, uint32_t* query_begins, uint32_t* num_blocks,
    __gm__ int32_t* block_table, __gm__ uint32_t* physical, __ubuf__ volatile Workspace* workspace,
    __gm__ uint16_t* mapping, uint32_t num_queries
) {
    constexpr uint32_t kRowCapacity = kMaxOutputTokens / kSparseBlockKV;
    constexpr uint32_t kBlocksPerPage = kCompactPageTokens / kSparseBlockKV;
    constexpr uint32_t kNumWarps = kThreads / 32;
    const uint32_t thread_idx = threadIdx.x, lane_idx = thread_idx % 32, warp_idx = thread_idx / 32;
    const uint32_t histogram_idx = thread_idx ^ warp_idx;
    const uint32_t num_q_block_buckets = 1u << num_queries;
    auto ub_header = &workspace->header;
    auto ub_bucket_bases = ub_header->bucket_bases;
    // Generalize DeepGEMM's single-row sorted-pair path to identical rows.
    // The shared bucket starts at zero in every row, even if their rank cuts differ.
    if (same_candidates(rows, num_blocks, num_queries, workspace->warp_mismatch)) {
        const uint32_t count = num_blocks[0], padded = ceil_div(count, kBlocksPerPage) * kBlocksPerPage;
        if (thread_idx < kNumBuckets) {
            ub_header->bucket_counts[thread_idx] = thread_idx == num_q_block_buckets - 1 ? count : 0;
            ub_bucket_bases[thread_idx] = 0;
        }
        if (warp_idx < kBlockQ && lane_idx < kNumBuckets)
            ub_header->query_bases[warp_idx][lane_idx] = 0;
        for (uint32_t i = 2 * thread_idx; i < padded; i += 2 * kThreads) {
            const uint32_t a = i < count ? physical_token<kSparseBlockKV, kPageKV>(block_table, rows[0][i]) : 0xffffffffu;
            const uint32_t b = i + 1 < count ? physical_token<kSparseBlockKV, kPageKV>(block_table, rows[0][i + 1]) : 0xffffffffu;
            reinterpret_cast<__gm__ uint64_t*>(physical)[i / 2] =
                static_cast<uint64_t>(min(a, b)) | static_cast<uint64_t>(max(a, b)) << 32;
            for (uint32_t q = 0; q < num_queries; ++q) {
                const uint32_t pos = query_begins[q] + i;
                if (i < count)
                    mapping[q * kRowCapacity + pos] = pos + (a > b);
                if (i + 1 < count)
                    mapping[q * kRowCapacity + pos + 1] = pos + 1 - (a > b);
            }
        }
        asc_syncthreads();
        return;
    }

    auto ub_histogram = workspace->histogram;
    if (!thread_idx)
        ub_header->bucket_counts[0] = 0;
    for (uint32_t mask = 1; mask < num_q_block_buckets; ++mask)
        ub_histogram[(mask - 1) * kThreads + histogram_idx] = 0;
    uint32_t first[kBlockQ], positions[kBlockQ], original[kBlockQ], total;
    const uint32_t begin = sorted_union_partition<kBlockQ>(rows, num_blocks, thread_idx, kThreads, first, total);
    const uint32_t end = (thread_idx + 1) * total / kThreads;
    #pragma unroll
    for (uint32_t q = 0; q < kBlockQ; ++q)
        positions[q] = first[q];
    for (uint32_t consumed = begin; consumed < end;) {
        uint32_t block;
        const uint32_t mask = sorted_union_advance<kBlockQ>(rows, num_blocks, positions, original, block);
        ++ub_histogram[(mask - 1) * kThreads + histogram_idx];
        consumed += __popc(mask);
    }
    asc_syncthreads();
    // Each warp scans its buckets in sorted partition order.
    for (uint32_t bucket_idx = warp_idx + 1; bucket_idx < num_q_block_buckets; bucket_idx += kNumWarps) {
        uint32_t num_lane_blocks = 0, thread_counts[kThreads / 32];
        #pragma unroll
        for (uint32_t scan_idx = 0; scan_idx < kThreads / 32; ++ scan_idx) {
            const uint32_t thread_offset = lane_idx * (kThreads / 32) + scan_idx, num_thread_blocks = ub_histogram[(bucket_idx - 1) * kThreads + (thread_offset ^ (thread_offset >> 5))];
            thread_counts[scan_idx] = num_thread_blocks;
            num_lane_blocks += num_thread_blocks;
        }
        const uint32_t block_prefix = warp_prefix_sum(num_lane_blocks, lane_idx);
        uint32_t block_offset = block_prefix - num_lane_blocks;
        #pragma unroll
        for (uint32_t scan_idx = 0; scan_idx < kThreads / 32; ++ scan_idx) {
            const uint32_t thread_offset = lane_idx * (kThreads / 32) + scan_idx, num_thread_blocks = thread_counts[scan_idx];
            ub_histogram[(bucket_idx - 1) * kThreads + (thread_offset ^ (thread_offset >> 5))] = block_offset;
            block_offset += num_thread_blocks;
        }
        if (lane_idx == 31)
            ub_header->bucket_counts[bucket_idx] = block_prefix;
    }
    asc_syncthreads();
    // Place buckets in mask order; each warp scans the same 16 bucket counts.
    const uint32_t num_bucket_blocks = lane_idx < num_q_block_buckets ? ub_header->bucket_counts[lane_idx] : 0;
    if (warp_idx == 0) {
        const uint32_t num_aligned_blocks = (num_bucket_blocks + kBlocksPerPage - 1) / kBlocksPerPage * kBlocksPerPage;
        const uint32_t prefix = warp_prefix_sum(num_aligned_blocks, lane_idx);
        if (lane_idx < kNumBuckets) {
            ub_bucket_bases[lane_idx] = prefix - num_aligned_blocks;
            if (lane_idx >= num_q_block_buckets)
                ub_header->bucket_counts[lane_idx] = 0;
        }
    }
    if (warp_idx < num_queries) {
        const uint32_t num_selected_blocks = (lane_idx >> warp_idx & 1) ? num_bucket_blocks : 0;
        const uint32_t prefix = warp_prefix_sum(num_selected_blocks, lane_idx);
        if (lane_idx < kNumBuckets)
            ub_header->query_bases[warp_idx][lane_idx] = prefix - num_selected_blocks;
    }
    asc_syncthreads();
    // The second pass writes each query's compact-to-original permutation.
    #pragma unroll
    for (uint32_t q = 0; q < kBlockQ; ++q)
        positions[q] = first[q];
    for (uint32_t consumed = begin; consumed < end;) {
        uint32_t block;
        const uint32_t mask = sorted_union_advance<kBlockQ>(rows, num_blocks, positions, original, block);
        const uint32_t rank = ub_histogram[(mask - 1) * kThreads + histogram_idx]++;
        const uint32_t token = physical_token<kSparseBlockKV, kPageKV>(block_table, block);
        physical[ub_bucket_bases[mask] + rank] = token;
        for (uint32_t q = 0; q < num_queries; ++q)
            if ((mask >> q) & 1u)
                mapping[q * kRowCapacity + query_begins[q] + ub_header->query_bases[q][mask] + rank] =
                    query_begins[q] + original[q];
        consumed += __popc(mask);
    }
    asc_threadfence();
    asc_syncthreads();
    // Each pair belongs to a single mask. Swap its reverse mappings together
    // with the physical addresses, then pad to whole compact pages.
    for (uint32_t mask = 1; mask < num_q_block_buckets; ++mask) {
        const uint32_t count = ub_header->bucket_counts[mask];
        const uint32_t base = ub_bucket_bases[mask];
        const uint32_t padded = ceil_div(count, kBlocksPerPage) * kBlocksPerPage;
        for (uint32_t i = 2 * thread_idx; i < padded; i += 2 * kThreads) {
            const uint32_t a = i < count ? physical[base + i] : 0xffffffffu;
            const uint32_t b = i + 1 < count ? physical[base + i + 1] : 0xffffffffu;
            if (a > b) {
                for (uint32_t q = 0; q < num_queries; ++q) {
                    if (!((mask >> q) & 1u))
                        continue;
                    auto pair = mapping + q * kRowCapacity + query_begins[q] + ub_header->query_bases[q][mask] + i;
                    const uint16_t tmp = pair[0];
                    pair[0] = pair[1];
                    pair[1] = tmp;
                }
            }
            reinterpret_cast<__gm__ uint64_t*>(physical + base)[i / 2] =
                static_cast<uint64_t>(min(a, b)) | static_cast<uint64_t>(max(a, b)) << 32;
        }
    }
}

template <uint32_t kSparseBlockKV, uint32_t kSplitKV, uint32_t kNumAICores>
__simt_callee__ __aicore__ inline void emit_bucket_kv_splits(
    __ubuf__ volatile LocalHeader* ub_header, __gm__ uint32_t* kv_splits, uint32_t kv_split_cursor,
    uint32_t query_begin, uint64_t physical_begin, uint32_t* query_begins, uint32_t* query_counts, uint32_t num_q_block_queries
) {
    constexpr uint32_t kRowCapacity = kMaxOutputTokens / kSparseBlockKV, kNumThreads = kThreads;
    constexpr uint32_t kBlocksPerSplitKV = kSplitKV / kSparseBlockKV, kBlocksPerPage = kCompactPageTokens / kSparseBlockKV;
    const uint32_t lane_idx = threadIdx.x % 32;
    if (num_q_block_queries == 1) {
        const uint32_t num_blocks = query_counts[0], num_kv_splits = (num_blocks + kBlocksPerSplitKV - 1) / kBlocksPerSplitKV;
        if (threadIdx.x == 0)
            ub_header->kv_split_end = kv_split_cursor + num_kv_splits;
        for (uint32_t kv_split_idx = threadIdx.x; kv_split_idx < num_kv_splits; kv_split_idx += kNumThreads) {
            const uint32_t block_begin = kv_split_idx * kBlocksPerSplitKV, num_valid_blocks = min(kBlocksPerSplitKV, num_blocks - block_begin);
            auto kv_split = reinterpret_cast<__gm__ SplitKV*>(reinterpret_cast<__gm__ SplitKVRange*>(kv_splits) + 2 * kNumAICores) + kv_split_cursor + kv_split_idx;
            kv_split->compact_page_idx = (physical_begin + block_begin) / kBlocksPerPage;
            kv_split->control = 1u | (num_valid_blocks << SplitKV::kNumBlocksShift) | (1u << SplitKV::kNumQBlockQueriesShift) |
                (kv_split_idx == 0 ? SplitKV::kQBlockBegin : 0u) | (kv_split_idx + 1 == num_kv_splits ? SplitKV::kQBlockEnd : 0u);
            kv_split->query_begin = query_begin;
            kv_split->num_q_block_kv_splits = kv_split_idx == 0 ? num_kv_splits : 0;
            kv_split->map_begins[0] = query_begins[0] + block_begin;
            kv_split->map_begins[1] = 0;
            if (kv_split_idx == 0 || kv_split_idx + 1 == num_kv_splits)
                for (uint32_t query_idx = 0; query_idx < kBlockQ; ++ query_idx)
                    kv_split->output_ranges[query_idx] = query_begins[query_idx] * kSparseBlockKV | (query_counts[query_idx] * kSparseBlockKV) << 16;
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
    for (uint32_t query_idx = 0; query_idx < num_q_block_queries; ++ query_idx)
        query_bases[query_idx] = lane_idx < kNumBuckets ? ub_header->query_bases[query_idx][lane_idx] : 0;
    const uint32_t shared_prefix = warp_prefix_sum(num_bucket_query_pairs == 2 ? num_bucket_kv_splits : 0, lane_idx);
    const uint32_t aiv0_prefix = warp_prefix_sum(num_bucket_query_pairs == 1 && aiv_idx == 0 ? num_bucket_kv_splits : 0, lane_idx);
    const uint32_t aiv1_prefix = warp_prefix_sum(num_bucket_query_pairs == 1 && aiv_idx == 1 ? num_bucket_kv_splits : 0, lane_idx);
    const uint32_t num_shared_kv_splits = asc_shfl(shared_prefix, 31);
    const uint32_t num_aiv0_kv_splits = asc_shfl(aiv0_prefix, 31), num_aiv1_kv_splits = asc_shfl(aiv1_prefix, 31);
    const uint32_t num_other_aiv_kv_splits = aiv_idx ? num_aiv0_kv_splits : num_aiv1_kv_splits;
    const uint32_t bucket_split_begin = (num_bucket_query_pairs == 2 ? shared_prefix : aiv_idx ? aiv1_prefix : aiv0_prefix) - num_bucket_kv_splits;
    // Spread KV splits across lanes, including heavily shared buckets.
    const uint32_t kv_split_end = warp_prefix_sum(num_bucket_kv_splits, lane_idx), num_q_block_kv_splits = asc_shfl(kv_split_end, 31);
    if (threadIdx.x == 0)
        ub_header->kv_split_end = kv_split_cursor + num_q_block_kv_splits;
    for (uint32_t split_base = threadIdx.x - lane_idx; split_base < num_q_block_kv_splits; split_base += kNumThreads) {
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
        for (uint32_t query_idx = 0; query_idx < num_q_block_queries; ++ query_idx)
            kv_split_query_bases[query_idx] = asc_shfl(query_bases[query_idx], bucket_idx);
        if (split_base + lane_idx >= num_q_block_kv_splits)
            continue;
        const uint32_t block_begin = kv_split_idx * kBlocksPerSplitKV, num_valid_blocks = min(kBlocksPerSplitKV, num_bucket_blocks - block_begin);
        // Shared KV splits first, then interleave AIV0-only and AIV1-only KV splits.
        const uint32_t local_kv_split_idx = kv_split_begin + kv_split_idx;  // Within the shared or single-AIV list.
        const uint32_t q_block_kv_split_idx = num_query_pairs == 2 ? local_kv_split_idx : num_shared_kv_splits + local_kv_split_idx + min(local_kv_split_idx + kv_split_aiv_idx, num_peer_kv_splits);
        auto kv_split = reinterpret_cast<__gm__ SplitKV*>(reinterpret_cast<__gm__ SplitKVRange*>(kv_splits) + 2 * kNumAICores) + kv_split_cursor + q_block_kv_split_idx;
        kv_split->compact_page_idx = physical_begin / kBlocksPerPage + (bucket_base + block_begin) / kBlocksPerPage;
        kv_split->control = bucket_idx | (num_valid_blocks << SplitKV::kNumBlocksShift) | (num_q_block_queries << SplitKV::kNumQBlockQueriesShift) |
            (q_block_kv_split_idx == 0 ? SplitKV::kQBlockBegin : 0u) | (q_block_kv_split_idx + 1 == num_q_block_kv_splits ? SplitKV::kQBlockEnd : 0u);
        kv_split->query_begin = query_begin;
        kv_split->num_q_block_kv_splits = q_block_kv_split_idx == 0 ? num_q_block_kv_splits : 0;
        if (q_block_kv_split_idx == 0 || q_block_kv_split_idx + 1 == num_q_block_kv_splits)
            for (uint32_t query_idx = 0; query_idx < kBlockQ; ++ query_idx)
                kv_split->output_ranges[query_idx] = query_begins[query_idx] * kSparseBlockKV | (query_counts[query_idx] * kSparseBlockKV) << 16;
        for (uint32_t pair_idx = 0; pair_idx < 2; ++ pair_idx) {
            const uint32_t query_mask = bucket_idx >> (pair_idx * 2) & 3;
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

// Cut only the first and last QBlock; the complete QBlocks keep their full query ranges.
template <uint32_t kCapacity, uint32_t kSparseBlockKV, uint32_t kPageKV, uint32_t kSplitKV, uint32_t kNumAICores>
__simt_vf__ __launch_bounds__(kThreads) inline void build_q_block_interval(
    __gm__ uint32_t* candidates, __ubuf__ volatile Workspace* workspace, uint32_t num_q_block_queries, uint64_t packed_block_counts, uint32_t cost,
    __gm__ int32_t* block_table, __gm__ uint32_t* physical_kv_token_starts, __gm__ uint16_t* mapping, __gm__ uint32_t* kv_splits,
    uint32_t query_begin, uint32_t core_idx, uint64_t begin_cost, uint64_t end_cost
) {
    constexpr uint32_t kRowCapacity = kMaxOutputTokens / kSparseBlockKV, kBlocksPerSplitKV = kSplitKV / kSparseBlockKV;
    const uint32_t thread_idx = threadIdx.x;
    auto ub_header = &workspace->header;
    uint32_t kv_split_cursor = ub_header->kv_split_end;
    const bool is_first_q_block = kv_split_cursor == 0;
    uint32_t query_begins[kBlockQ], query_ends[kBlockQ], query_counts[kBlockQ], num_input_blocks = 0;
    __gm__ uint32_t* rows[kBlockQ];
    #pragma unroll
    for (uint32_t query_idx = 0; query_idx < kBlockQ; ++ query_idx) {
        query_counts[query_idx] = query_idx < num_q_block_queries ? (packed_block_counts >> (query_idx * 16)) & 65535u : 0;
        rows[query_idx] = candidates + (query_idx < num_q_block_queries ? query_idx * kCapacity : 0);
        query_begins[query_idx] = 0;
        query_ends[query_idx] = query_counts[query_idx];
        num_input_blocks += query_counts[query_idx];
    }
    if (begin_cost || end_cost < cost) {
        uint32_t num_partition_items;
        if (begin_cost)
            sorted_union_partition<kBlockQ>(rows, query_counts, (begin_cost * num_input_blocks + cost - 1) / cost, num_input_blocks, query_begins, num_partition_items);
        if (end_cost < cost)
            sorted_union_partition<kBlockQ>(rows, query_counts, (end_cost * num_input_blocks + cost - 1) / cost, num_input_blocks, query_ends, num_partition_items);
    }
    uint32_t input_begin = 0, input_end = 0;
    #pragma unroll
    for (uint32_t query_idx = 0; query_idx < kBlockQ; ++ query_idx) {
        query_counts[query_idx] = query_ends[query_idx] - query_begins[query_idx];
        input_begin += query_begins[query_idx];
        input_end += query_ends[query_idx];
    }
    if (input_begin == input_end)
        return;
    if (is_first_q_block)
        kv_split_cursor = query_begin * get_max_kv_splits_per_q_block(kCapacity, kSparseBlockKV, kSplitKV) + input_begin / kBlocksPerSplitKV + core_idx * kNumBuckets;
    if (thread_idx == 0 && is_first_q_block)
        ub_header->kv_split_begin = kv_split_cursor;
    constexpr uint32_t kBlocksPerPage = kCompactPageTokens / kSparseBlockKV;
    const uint64_t physical_begin = static_cast<uint64_t>(query_begin) * (kCapacity + kPhysicalBlockSlack) + input_begin / kBlocksPerPage * kBlocksPerPage + core_idx * get_boundary_blocks(kSparseBlockKV);
    for (uint32_t q = 0; q < num_q_block_queries; ++q)
        rows[q] += query_begins[q];
    bucket_q_block_interval<kSparseBlockKV, kPageKV>(
        rows, query_begins, query_counts, block_table, physical_kv_token_starts + physical_begin,
        workspace, mapping + static_cast<uint64_t>(query_begin) * kRowCapacity, num_q_block_queries);
    emit_bucket_kv_splits<kSparseBlockKV, kSplitKV, kNumAICores>(
        ub_header, kv_splits, kv_split_cursor, query_begin, physical_begin, query_begins, query_counts, num_q_block_queries);
    asc_threadfence();
}

__simt_vf__ __launch_bounds__(32) inline void publish_kv_split_range(__gm__ SplitKVRange* range, __ubuf__ volatile LocalHeader* ub_header) {
    if (threadIdx.x == 0) {
        range->begin = ub_header->kv_split_begin;
        range->end = ub_header->kv_split_end;
    }
    asc_threadfence();
}

// Advance a prepare boundary to the next request-local group.
__aicore__ inline uint32_t align_q_block_begin(__gm__ uint32_t* request_indices, uint32_t query_idx, uint32_t num_q_tokens) {
    if (query_idx >= num_q_tokens)
        return num_q_tokens;
    const uint32_t request_idx = request_indices[query_idx];
    uint32_t request_begin = query_idx;
    while (request_begin && request_indices[request_begin - 1] == request_idx)
        -- request_begin;
    while (query_idx < num_q_tokens && request_indices[query_idx] == request_idx && (query_idx - request_begin) % kBlockQ)
        ++ query_idx;
    return query_idx;
}

// Keep the main core interval; balance its two prepare AIVs by selected block count.
template <uint32_t kCapacity, uint32_t kSparseBlockKV, uint32_t kPageKV, uint32_t kSplitKV, uint32_t kNumAICores>
__aicore__ inline void build_aiv_interval(
    __gm__ QBlockStats* q_block_stats, __gm__ uint64_t* range_costs,
    __gm__ uint32_t* request_indices, __gm__ int32_t* sparse_indices, __gm__ int32_t* block_table, uint64_t block_table_stride, __gm__ uint32_t* physical_kv_token_starts,
    __gm__ uint16_t* mapping, __gm__ uint32_t* kv_splits, uint32_t num_q_tokens, uint32_t aiv_idx
) {
    const uint32_t core_idx = aiv_idx / 2, aiv_idx_in_core = aiv_idx % 2;
    constexpr uint32_t kRanges = 2 * kNumAICores;
    static_assert(kRanges == 64);
    auto workspace = reinterpret_cast<__ubuf__ Workspace*>(0);
    auto cursor = reinterpret_cast<__ubuf__ volatile PrepareCursor*>(workspace->histogram);
    cce::async_invoke<find_range>(cce::dim3(32), range_costs, &workspace->header, cursor, core_idx);
    // The scalar interval walk reads the matching per-query counts and costs.
    dcci(reinterpret_cast<__gm__ void*>(q_block_stats), cache_line_t::ENTIRE_DATA_CACHE);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    asc_ub_dcci_single(workspace->histogram);
    const uint64_t total = cursor->total, range_prefix = cursor->prefix;
    const uint64_t cost_begin = (total * core_idx + kNumAICores - 1) / kNumAICores;
    const uint64_t cost_end = (total * (core_idx + 1) + kNumAICores - 1) / kNumAICores;
    const uint32_t range = cursor->range;
    const uint32_t query_begin = align_q_block_begin(
        request_indices, (static_cast<uint64_t>(range) * num_q_tokens + kRanges - 1) / kRanges, num_q_tokens);
    uint64_t cost_prefix = range_prefix;
    // Estimate selected blocks in this core interval; exact main rank cuts stay unchanged.
    const auto count_selected_blocks = [&](__gm__ QBlockStats* stats, uint64_t prefix) __aicore__ {
        const uint32_t cost = stats->cost;
        if (!cost || prefix + cost <= cost_begin)
            return uint64_t{0};
        const uint64_t packed_block_counts = stats->packed_block_counts[0] | (static_cast<uint64_t>(stats->packed_block_counts[1]) << 32);
        uint64_t num_selected_blocks = 0;
        #pragma unroll
        for (uint32_t query_offset = 0; query_offset < kBlockQ; ++ query_offset)
            num_selected_blocks += (packed_block_counts >> (query_offset * 16)) & 65535u;
        if (cost_begin <= prefix && prefix + cost <= cost_end)
            return num_selected_blocks;
        const uint64_t overlap = min(prefix + cost, cost_end) - max(prefix, cost_begin);
        return (overlap * num_selected_blocks + cost - 1) / cost;
    };
    uint64_t num_core_blocks = 0;
    for (uint32_t query_idx = query_begin; query_idx < num_q_tokens && cost_prefix < cost_end;) {
        num_core_blocks += count_selected_blocks(q_block_stats + query_idx, cost_prefix);
        cost_prefix += q_block_stats[query_idx].cost;
        query_idx += q_block_stats[query_idx].num_q_block_queries;
    }
    cost_prefix = range_prefix;
    uint64_t block_prefix = 0;
    for (uint32_t query_idx = query_begin; query_idx < num_q_tokens && cost_prefix < cost_end;) {
        auto stats = q_block_stats + query_idx;
        const uint32_t num_q_block_queries = stats->num_q_block_queries, cost = stats->cost;
        const uint64_t num_blocks_in_q_block = count_selected_blocks(stats, cost_prefix);
        const bool is_second_aiv = 2 * block_prefix + num_blocks_in_q_block >= num_core_blocks;
        block_prefix += num_blocks_in_q_block;
        if (!aiv_idx_in_core && is_second_aiv)
            break;
        if (cost && cost_prefix + cost > cost_begin && aiv_idx_in_core == is_second_aiv) {
            const uint64_t packed_block_counts = stats->packed_block_counts[0] | (static_cast<uint64_t>(stats->packed_block_counts[1]) << 32);
            cce::async_invoke<build_q_block_interval<kCapacity, kSparseBlockKV, kPageKV, kSplitKV, kNumAICores>>(
                cce::dim3(kThreads), reinterpret_cast<__gm__ uint32_t*>(sparse_indices) + static_cast<uint64_t>(query_idx) * kCapacity,
                workspace, num_q_block_queries, packed_block_counts, cost,
                block_table + static_cast<uint64_t>(query_idx) * block_table_stride,
                physical_kv_token_starts, mapping, kv_splits, query_idx, core_idx,
                cost_begin > cost_prefix ? cost_begin - cost_prefix : 0, min(static_cast<uint64_t>(cost), cost_end - cost_prefix));
        }
        cost_prefix += cost;
        query_idx += num_q_block_queries;
    }
    cce::async_invoke<publish_kv_split_range>(
        cce::dim3(32), reinterpret_cast<__gm__ SplitKVRange*>(kv_splits) + aiv_idx, &workspace->header);
}

template <uint32_t kNumMaxSparseBlocks, uint32_t kSparseBlockKV, uint32_t kPageKV, uint32_t kSplitKV, uint32_t kNumAIVs>
__aicore__ inline void paged_sparse_mqa_prepare_impl(
    __gm__ int32_t* sparse_kv_block_indices, __gm__ uint32_t* context_lens, __gm__ uint32_t* indices, __gm__ int32_t* block_table,
    __gm__ uint32_t* physical_kv_token_starts, __gm__ uint16_t* mapping, __gm__ QBlockStats* q_block_stats,
    __gm__ uint64_t* range_costs, uint64_t num_q_tokens, uint64_t block_table_stride, __gm__ uint32_t* dst_kv_splits,
    uint32_t aiv_idx, uint32_t stage, __gm__ uint32_t* compact_lens
) {
    asc_init();
    constexpr uint32_t kRowCapacity = kMaxOutputTokens / kSparseBlockKV;
    static_assert(kNumMaxSparseBlocks <= kRowCapacity && kNumAIVs <= 64);
    static_assert(kNumAIVs * sizeof(uint64_t) <= kMetadataAlignmentBytes);
    if (stage == 0) {
        const uint32_t first = (aiv_idx * num_q_tokens + kNumAIVs - 1) / kNumAIVs;
        const uint32_t end = ((aiv_idx + 1) * num_q_tokens + kNumAIVs - 1) / kNumAIVs;
        const uint32_t begin = first < end ? align_q_block_begin(indices, first, num_q_tokens) : first;
        cce::async_invoke<plan_range<kNumMaxSparseBlocks, kSparseBlockKV>>(
            cce::dim3(32), context_lens, indices, q_block_stats, range_costs + aiv_idx, begin, end,
            static_cast<uint32_t>(num_q_tokens), sparse_kv_block_indices, compact_lens, first);
    } else {
        build_aiv_interval<kNumMaxSparseBlocks, kSparseBlockKV, kPageKV, kSplitKV, kNumAIVs / 2>(
            q_block_stats, range_costs, indices, sparse_kv_block_indices, block_table, block_table_stride,
            physical_kv_token_starts, mapping, dst_kv_splits, static_cast<uint32_t>(num_q_tokens), aiv_idx);
    }
    asc_sync_pipe(PIPE_ALL);
}

} // namespace deep_gemm::paged_sparse_mqa_logits_metadata

namespace {
template <typename T>
__aicore__ inline __gm__ T* data(__gm__ int64_t* args, int slot) {
    auto tensor = reinterpret_cast<__gm__ Tensor*>(args[slot]);
    return reinterpret_cast<__gm__ T*>(tensor->buffer.addr) + tensor->start_offset;
}

__aicore__ inline __attribute__((always_inline)) void paged_dense(__gm__ int64_t* args) {
    deep_gemm::paged_mqa_logits_metadata_simt_impl<512, 32>(
        static_cast<uint32_t>(args[3]), data<uint32_t>(args, 0), data<uint32_t>(args, 1),
        data<uint32_t>(args, 2), get_block_idx(args));
}

__aicore__ inline __attribute__((always_inline)) void prefill_sparse(__gm__ int64_t* args) {
    deep_gemm::layout::sparse_mqa_logits::MetadataHeader layout = {
        static_cast<uint32_t>(args[6]), static_cast<uint32_t>(args[7]),
        static_cast<uint32_t>(args[8]), static_cast<uint32_t>(args[9]),
    };
    deep_gemm::sparse_mqa_logits_metadata::sparse_mqa_logits_metadata<8>(
        data<int32_t>(args, 0), data<uint32_t>(args, 1), data<uint32_t>(args, 2),
        static_cast<uint32_t>(args[4]), static_cast<uint32_t>(args[5]), layout,
        data<uint32_t>(args, 3), get_block_idx(args),
        static_cast<uint32_t>(args[10]), static_cast<uint32_t>(args[11]), static_cast<uint32_t>(args[12]),
        static_cast<uint32_t>(args[13]));
}

__aicore__ inline __attribute__((always_inline)) void paged_sparse(__gm__ int64_t* args) {
    const uint64_t saved_ctrl = get_ctrl();
    auto sparse_blocks = data<int32_t>(args, 0);
    auto context_lens = data<uint32_t>(args, 1);
    auto block_table = data<int32_t>(args, 3);
    auto physical = data<uint32_t>(args, 4);
    auto mapping = data<uint16_t>(args, 5);
    auto stats = reinterpret_cast<__gm__ deep_gemm::layout::paged_sparse_mqa_logits::QBlockStats*>(data<uint8_t>(args, 6));
    auto range_costs = data<uint64_t>(args, 7);
    auto kv_splits = data<uint32_t>(args, 8);
    const uint64_t num_tokens = static_cast<uint64_t>(args[10]);
    const uint64_t table_stride = static_cast<uint64_t>(args[11]);
    const uint32_t aiv_idx = get_block_idx(args);
    const uint32_t stage = static_cast<uint32_t>(args[12]);
    deep_gemm::paged_sparse_mqa_logits_metadata::paged_sparse_mqa_prepare_impl<2048, 8, 128, 512, 64>(
        sparse_blocks, context_lens, data<uint32_t>(args, 2), block_table, physical, mapping, stats,
        range_costs, num_tokens, table_stride, kv_splits, aiv_idx, stage, data<uint32_t>(args, 9));
    set_ctrl(saved_ctrl);
}
}  // namespace

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
#if defined(__DAV_VEC__)
    // Dense starts with a length vector. Both sparse signatures start with
    // a block matrix, then slot 3 is the byte workspace or the INT32 page table.
    const auto* first = reinterpret_cast<__gm__ Tensor*>(args[0]);
    if (first->ndims == 1) {
        paged_dense(args);
    } else if (reinterpret_cast<__gm__ Tensor*>(args[3])->dtype == DataType::UINT8) {
        prefill_sparse(args);
    } else {
        paged_sparse(args);
    }
#endif
}
#endif

// Score gathered Prefill KV or paged Decode KV.
#if defined(INDEXER_SCORE)
namespace deep_gemm {
using namespace __cce_simd;

// Pack SF into 16-token L0B_MX fragments.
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

// MTE3 requires a 32B-aligned UB source.
constexpr uint32_t kLogitsAlignElems = 32 / sizeof(bfloat16_t);

// Align the row head for MTE3.
__simd_vf__ inline void vf_mqa_logits_stage_head(__ubuf__ bfloat16_t* dst, __ubuf__ bfloat16_t* src) {
    vector_load_unalign desc;
    asc_loadunalign_pre(desc, src);
    vector_bfloat16_t v;
    asc_loadunalign(v, desc, src);
    asc_storealign(dst, v, asc_create_mask_b16(PAT_ALL));
}

// Restore logical page order.
// PAGE64 swaps vector halves; PAGE128 swaps vector destinations.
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
        vector_bfloat16_t low, high, swapped, unused;
        asc_intlv(low, high, src, src);
        asc_deintlv(swapped, unused, high, low);
        uint32_t num_swap_elems = ((reversed_pairs >> vec_idx) & 1u) * kNumElemsPerVecReg;
        asc_select(src, swapped, src, asc_update_mask_b16(num_swap_elems));
    }
    static_assert(kPageSize == 0 or kPageSize == 64 or kPageSize == 128);
    asc_storealign(dst, src, asc_create_mask_b16(PAT_ALL));
}

template <uint32_t kPageSize, uint32_t kNumElems, uint32_t kNumHeads, uint32_t SPLIT_KV, uint32_t kNumQueries>
__simd_vf__ inline void vf_mqa_logits_reduce(
    __ubuf__ bfloat16_t* score, __ubuf__ bfloat16_t* weights,
    __ubuf__ bfloat16_t* line,
    uint32_t q_token_idx, uint32_t q_idx,
    uint32_t reversed_pairs
) {
    constexpr uint32_t kNumElemsPerVecReg = asc_get_vf_len() / sizeof(bfloat16_t);
    constexpr uint32_t kNumVecRegs = kNumElems / kNumElemsPerVecReg;
    static_assert(kNumElems % kNumElemsPerVecReg == 0 and kNumVecRegs >= 1 and kNumVecRegs <= 4);
    static_assert((kNumQueries == 1 or kNumQueries == 2) and (SPLIT_KV == 256 or SPLIT_KV == 512));
    vector_bool mask = asc_create_mask_b16(PAT_ALL);
    vector_bfloat16_t sum[kNumVecRegs][kNumQueries];
    #pragma unroll
    for (uint32_t vec_idx = 0; vec_idx < kNumVecRegs; ++ vec_idx) {
        #pragma unroll
        for (uint32_t query_idx = 0; query_idx < kNumQueries; ++ query_idx)
            asc_duplicate_scalar(sum[vec_idx][query_idx], static_cast<bfloat16_t>(0), mask);
    }

    const uint32_t qh0 = q_token_idx * kNumHeads;
    const uint32_t qh1 = qh0 + kNumHeads;
    auto weight_ptr_0 = weights + q_idx * aligned(kNumHeads, kLogitsAlignElems);
    auto weight_ptr_1 = weight_ptr_0 + aligned(kNumHeads, kLogitsAlignElems);
    auto score_ptr_0 = score + qh0 * kNumElems;
    auto score_ptr_1 = score + qh1 * kNumElems;
    #pragma unroll 2
    for (uint32_t h = 0; h < kNumHeads; ++ h) {
        vector_bfloat16_t w0, w1;
        asc_loadalign_brc_postupdate(w0, weight_ptr_0, 1);
        if constexpr (kNumQueries == 2)
            asc_loadalign_brc_postupdate(w1, weight_ptr_1, 1);
        #pragma unroll
        for (uint32_t vec_idx = 0; vec_idx < kNumVecRegs; ++ vec_idx) {
            vector_bfloat16_t score_0, score_1;
            asc_loadalign_postupdate(score_0, score_ptr_0, kNumElemsPerVecReg);
            asc_mula(sum[vec_idx][0], score_0, w0, mask);
            if constexpr (kNumQueries == 2) {
                asc_loadalign_postupdate(score_1, score_ptr_1, kNumElemsPerVecReg);
                asc_mula(sum[vec_idx][1], score_1, w1, mask);
            }
        }
    }

    #pragma unroll
    for (uint32_t vec_idx = 0; vec_idx < kNumVecRegs; ++ vec_idx) {
        if constexpr (kPageSize == 64 and kNumQueries == 2) {
            vector_bfloat16_t low, high, swapped0, swapped1;
            asc_intlv(low, high, sum[vec_idx][0], sum[vec_idx][1]);
            asc_deintlv(swapped0, swapped1, high, low);
            uint32_t num_swap_elems = ((reversed_pairs >> vec_idx) & 1u) * kNumElemsPerVecReg;
            const auto swap_mask = asc_update_mask_b16(num_swap_elems);
            asc_select(sum[vec_idx][0], swapped0, sum[vec_idx][0], swap_mask);
            asc_select(sum[vec_idx][1], swapped1, sum[vec_idx][1], swap_mask);
            asc_storealign(line + vec_idx * kNumElemsPerVecReg, sum[vec_idx][0], mask);
            asc_storealign(line + SPLIT_KV + vec_idx * kNumElemsPerVecReg, sum[vec_idx][1], mask);
        } else {
            #pragma unroll
            for (uint32_t query_idx = 0; query_idx < kNumQueries; ++ query_idx)
                vf_mqa_logits_store_bf16<kPageSize>(
                    line + query_idx * SPLIT_KV, sum[vec_idx][query_idx], reversed_pairs, vec_idx);
        }
    }
}

template <uint32_t kPageSize, uint32_t kNumQTokensPerTile, uint32_t kNumHeads, uint32_t SPLIT_KV>
__aicore__ inline uint32_t mqa_logits_reduce_queries(
    __ubuf__ bfloat16_t* score, __ubuf__ bfloat16_t* weight,
    __ubuf__ bfloat16_t* line,
    uint32_t q_token_idx,
    uint32_t num_q_tokens_in_tile, uint32_t issued_n,
    uint32_t reversed_pairs
) {
    uint32_t num_reduced_queries = 1;
    const auto reduce = [&](auto num_elems) __aicore__ {
        constexpr uint32_t kNumElems = decltype(num_elems)::value;
        if constexpr (kNumQTokensPerTile >= 2) {
            if (q_token_idx + 1 < kNumQTokensPerTile and q_token_idx + 1 < num_q_tokens_in_tile) {
                vf_mqa_logits_reduce<kPageSize, kNumElems, kNumHeads, SPLIT_KV, 2>(
                    score, weight, line, q_token_idx, q_token_idx, reversed_pairs);
                num_reduced_queries = 2;
                return;
            }
        }
        vf_mqa_logits_reduce<kPageSize, kNumElems, kNumHeads, SPLIT_KV, 1>(
            score, weight, line, q_token_idx, q_token_idx, reversed_pairs);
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

struct CandidateOutput {
    __gm__ bfloat16_t* scores = nullptr;
    __gm__ int32_t* counts = nullptr;
    uint64_t stride = 0;
};

template <
    bool kIsFP4,
    uint32_t kNumHeads, uint32_t kHeadDim,
    uint32_t SPLIT_KV, uint32_t MAD_M, uint32_t kNumCDStages,
    uint32_t kNumQStages, uint32_t kNumKVStages,
    uint32_t kPageSize,
    bool kUseAscendKVLayout,
    typename MakeScheduler
>
__aicore__ inline void mqa_logits_core_impl(
    gm_ptr<uint8_t, Major::K> q,
    gm_ptr<uint8_t, Major::K> kv,
    __gm__ int16_t* sf_q,
    __gm__ int16_t* sf_kv,
    gm_ptr<bfloat16_t, Major::K> weights,
    gm_ptr<bfloat16_t, Major::K> logits,
    const MakeScheduler& make_scheduler, uint32_t core_id, uint32_t subblock_id, CandidateOutput candidates = {}
) {
    constexpr bool kIsPaged = kPageSize != 0;
    static_assert(kNumKVStages % 2 == 0, "SF stages alternate between two AIVs");
    static_assert(SPLIT_KV == 256 or SPLIT_KV == 512, "Unsupported MQA KV tile");
    static_assert(kNumHeads >= 4 and kNumHeads <= 64 and kNumHeads % 4 == 0,
                  "Number of heads must be a multiple of 4 in [4, 64]");
    static_assert(kHeadDim == 64 or kHeadDim == 128, "Unsupported head dimension");
    using qk_dtype_t = std::conditional_t<kIsFP4, float4_e2m1x2_t, float8_e4m3_t>;

    constexpr uint32_t kNumVecElems = asc_get_vf_len() / sizeof(bfloat16_t);
    constexpr uint32_t MAD_M_PADDED = aligned(MAD_M, FRAC_MN);

    // Bound the Q block by L0A capacity.
    constexpr uint32_t kNumQHTilesPerBlock = MAD_M_PADDED <= 64 ? 8 : 512 / MAD_M_PADDED;
    constexpr uint32_t kNumQTokensPerBlock = kNumQHTilesPerBlock * MAD_M / kNumHeads;

    // One score tile covers MAD_M query/head rows.
    constexpr uint32_t kNumQTokensPerTile = MAD_M / kNumHeads;
    constexpr uint32_t kSFPairs = kHeadDim / MX_SF_DIVISOR;
    static_assert(kNumCDStages == 2 or kNumCDStages == 4, "MQA logits currently supports 2 or 4 CD stages");
    static_assert(MAD_M % kNumHeads == 0, "MAD_M must contain full query/head groups");
    static_assert(kNumQTokensPerTile > 0, "AIV score slice must contain at least one query");
    static_assert(SPLIT_KV != 512 or kNumCDStages == 2, "SPLIT_KV=512 expects 2 CD stages to fit L0C");

    constexpr l1_ptr<qk_dtype_t, Major::K> l1q(kNumQHTilesPerBlock * MAD_M_PADDED, kHeadDim, 0);
    constexpr uint32_t kKVDataBytesPerToken = kHeadDim / (kIsFP4 ? 2 : 1);
    constexpr uint32_t kKVPageBytes = kPageSize * (kKVDataBytesPerToken + kSFPairs * sizeof(int16_t));

    // Keep whole-page DATA and SF together in L1.
    constexpr uint32_t kKVStageRows = SPLIT_KV
        + (kIsPaged and kUseAscendKVLayout ? SPLIT_KV * kSFPairs * sizeof(int16_t) / kKVDataBytesPerToken : 0);
    constexpr l1_ptr<qk_dtype_t, Major::K> l1kv(kKVStageRows, kHeadDim, l1q.offset(kNumQStages));
    constexpr l1_ptr<int16_t> l1_sf_q(l1q.shape_mn, kSFPairs, l1kv.offset(kNumKVStages));
    constexpr l1_ptr<int16_t> l1_sf_kv(SPLIT_KV, kSFPairs, l1_sf_q.offset(kNumQStages));
    constexpr l0a_ptr<qk_dtype_t> l0a(MAD_M_PADDED, kHeadDim);
    constexpr l0b_ptr<qk_dtype_t> l0b(SPLIT_KV, kHeadDim);
    constexpr uint32_t kNumL0BStages =
        ((kIsPaged and kUseAscendKVLayout) or (!kIsFP4 and SPLIT_KV == 256)) and l0b.offset(2) <= L0BSizeBytes ? 2 : 1;

    // Reuse L0A operands across KV splits.
    constexpr uint32_t kNumL0AStages = 4;
    constexpr uint32_t kNumL0ATilesPerStage = kNumQHTilesPerBlock / kNumL0AStages;
    static_assert(kNumQHTilesPerBlock % kNumL0AStages == 0);
    static_assert(kNumL0AStages + kNumL0BStages <= 8, "Operand event overflow");
    constexpr l0c_ptr<float> l0c(MAD_M_PADDED, SPLIT_KV);

    constexpr uint32_t kNumWeightStages = 2;
    constexpr uint32_t kUBBudgetBytes = 248 * 1024;
    constexpr uint32_t kWeightStride = aligned(kNumHeads, kLogitsAlignElems);
    constexpr uint32_t kNumSFUBStages = kNumKVStages / 2;
    constexpr uint32_t kSFUBRows = kIsPaged and !kUseAscendKVLayout ? SPLIT_KV : 0;
    constexpr uint32_t kSharedUBBytes = kNumWeightStages * kNumQTokensPerBlock * kWeightStride * sizeof(bfloat16_t)
        + kNumSFUBStages * kSFUBRows * kSFPairs * sizeof(int16_t) + asc_get_vf_len();

    // Reserve one score and two logits buffers per stage.
    constexpr uint32_t kScoreStageBytes = (MAD_M_PADDED + 2 * kNumQTokensPerTile) * SPLIT_KV * sizeof(bfloat16_t);
    constexpr uint32_t kScoreCapacity = (kUBBudgetBytes - kSharedUBBytes) / kScoreStageBytes;
    constexpr uint32_t kNumScoreStages = kScoreCapacity < 3 ? kScoreCapacity : 3;
    static_assert(kNumScoreStages >= 2);
    constexpr ub_ptr<bfloat16_t> ub_accum(MAD_M_PADDED, SPLIT_KV, 0);
    constexpr ub_ptr<bfloat16_t> ub_weights(kNumQTokensPerBlock, kWeightStride, ub_accum.offset(kNumScoreStages));
    constexpr ub_ptr<bfloat16_t> ub_logits(kNumQTokensPerTile, SPLIT_KV, ub_weights.offset(kNumWeightStages));
    constexpr ub_ptr<bfloat16_t> ub_logits_head(1, asc_get_vf_len() / sizeof(bfloat16_t), ub_logits.offset(2 * kNumScoreStages));
    constexpr ub_ptr<int16_t> ub_sf_kv(kSFUBRows, kSFPairs, ub_logits_head.offset(1));

    // Candidate blocks never cross a paged split. Keep their stores paired with
    // the existing double-buffered BF16 logits and use one VF scratch vector.
    constexpr uint32_t kBlocksPerSplit = SPLIT_KV / 8;
    constexpr ub_ptr<bfloat16_t> ub_blocks(kNumQTokensPerTile, kBlocksPerSplit, ub_sf_kv.offset(kNumSFUBStages));
    constexpr ub_ptr<float> ub_max(1, kBlocksPerSplit, ub_blocks.offset(2 * kNumScoreStages));
    static_assert(!kIsPaged || ub_max.offset(1) <= kUBBudgetBytes);
    // Reserve flags 0/1 for scores/exit.
    constexpr uint32_t kSFIntraFlagBase = 3;
    static_assert(l1_sf_kv.offset(kIsPaged and kUseAscendKVLayout ? 0 : kNumKVStages) <= L1SizeBytes, "L1 overflow");
    static_assert(l0a.offset(kNumQHTilesPerBlock) <= L0ASizeBytes, "L0A overflow");
    static_assert(l0b.offset(kNumL0BStages) <= L0BSizeBytes, "L0B overflow");
    static_assert(l0c.offset(kNumCDStages) <= L0CSizeBytes, "L0C overflow");
    static_assert(ub_sf_kv.offset(kNumSFUBStages) <= kUBBudgetBytes, "Dynamic UB overflow");
    static_assert(!kIsPaged or kSFIntraFlagBase + kNumKVStages <= 16, "Scale flag overflow");

    auto scheduler = make_scheduler(core_id);
    const gm_ptr<int16_t, Major::MN> sf_q_t(scheduler.get_q_sf_stride(), reinterpret_cast<uintptr_t>(sf_q));
    const gm_ptr<qk_dtype_t, Major::K> q_t(q.stride_outer, q.addr, q.stride_batch);
    const gm_ptr<qk_dtype_t, Major::K> kv_t(kv.stride_outer, kv.addr, kv.stride_batch);
    uint32_t q_block_idx, kv_token_base, num_kv_splits;
    if ASCEND_IS_AIC {
        asc_set_mmad_direction_n();

        constexpr uint32_t kQEventBase = 0;
        constexpr uint32_t kKVEventBase = kNumQStages;
        set_flags<PIPE_M, PIPE_MTE1, kNumL0BStages + kNumL0AStages>();
        set_flags<PIPE_MTE1, PIPE_MTE2, kNumQStages, kQEventBase>();
        set_flags<PIPE_MTE1, PIPE_MTE2, kNumKVStages, kKVEventBase>();

        // Keep SF ownership across Q blocks.
        if constexpr (kIsPaged and !kUseAscendKVLayout)
            for (uint32_t stage_idx = 0; stage_idx < kNumKVStages; ++ stage_idx)
                set_intra_block(PIPE_MTE1, (stage_idx ^ 1u) & 1u, kSFIntraFlagBase + stage_idx);

        uint32_t q_stage_idx = 0, l0a_stage_idx = 0;
        uint32_t kv_stage_idx = 0;
        uint32_t cd_stage_idx = 0, num_active_tiles = 0;
        while (scheduler.next_q_block(q_block_idx, kv_token_base, num_kv_splits)) {
            const uint32_t q_base = scheduler.get_q_base(q_block_idx);
            const uint32_t num_q_tokens_in_block = scheduler.get_num_q_tokens_in_block(q_block_idx);
            const uint32_t num_qh_rows_in_block = num_q_tokens_in_block * kNumHeads;
            const uint32_t num_qh_tiles_in_block = ceil_div(num_qh_rows_in_block, MAD_M);

            asc_sync_wait(PIPE_MTE1, PIPE_MTE2, event_t(kQEventBase + q_stage_idx));
            if constexpr (MAD_M == MAD_M_PADDED) {
                fill_mn_tail_block(l1q[q_stage_idx], num_qh_rows_in_block, aligned(num_qh_rows_in_block, FRAC_MN));
                copy_gm_to_l1(l1q[q_stage_idx], q_t.index(q_base * kNumHeads, 0), num_qh_rows_in_block, kHeadDim,
                              asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
                copy_gm_to_l1_mx(l1_sf_q[q_stage_idx], sf_q_t.index(q_base * kNumHeads, 0), num_qh_rows_in_block,
                                 kSFPairs, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
            } else {
                constexpr l1_ptr<int16_t> l1_sf_q_tiles(MAD_M_PADDED, kSFPairs, l1_sf_q.addr);
                const l1_ptr<qk_dtype_t> l1q_m_tiles(MAD_M_PADDED, get_frac_k<qk_dtype_t>(), l1q[q_stage_idx].addr);
                for (uint32_t qh_tile_idx = 0; qh_tile_idx < num_qh_tiles_in_block; ++ qh_tile_idx) {
                    const uint32_t qh_base = qh_tile_idx * MAD_M;
                    const uint32_t num_m_rows = min(MAD_M, num_qh_rows_in_block - qh_base);
                    const uint32_t sf_q_tile_idx = q_stage_idx * kNumQHTilesPerBlock + qh_tile_idx;
                    const auto q_tile = l1q_m_tiles[qh_tile_idx].as_mad_aligned(l1q.shape_mn, kHeadDim);
                    const auto sf_q_tile = l1_sf_q_tiles[sf_q_tile_idx];
                    fill_mn_tail_block(q_tile, num_m_rows, MAD_M_PADDED);
                    copy_gm_to_l1(q_tile, q_t.index(q_base * kNumHeads + qh_base, 0), num_m_rows, kHeadDim,
                                  asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
                    copy_gm_to_l1_mx(sf_q_tile, sf_q_t.index(q_base * kNumHeads + qh_base, 0), num_m_rows, kSFPairs,
                                     asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
                }
            }
            asc_sync_notify(PIPE_MTE2, PIPE_MTE1, event_t(kQEventBase + q_stage_idx));

            asc_sync_wait(PIPE_MTE2, PIPE_MTE1, event_t(kQEventBase + q_stage_idx));
            const uint32_t num_l0a_stages = ceil_div(num_qh_tiles_in_block, kNumL0ATilesPerStage);
            const uint32_t l0a_tile_base = l0a_stage_idx * kNumL0ATilesPerStage;
            const auto q_ready_event_idx = event_t(kNumL0BStages + l0a_stage_idx);
            for (uint32_t stage_idx = 0; stage_idx < num_l0a_stages; ++ stage_idx)
                asc_sync_wait(PIPE_M, PIPE_MTE1, event_t(kNumL0BStages + (l0a_stage_idx + stage_idx) % kNumL0AStages));
            for (uint32_t qh_tile_idx = 0; qh_tile_idx < num_qh_tiles_in_block; ++ qh_tile_idx) {
                const uint32_t qh_base = qh_tile_idx * MAD_M;
                const uint32_t qh_padded_base = qh_tile_idx * MAD_M_PADDED;
                const uint32_t num_m_rows = min(MAD_M, num_qh_rows_in_block - qh_base);
                const auto l0a_tile = l0a[(l0a_tile_base + qh_tile_idx) % kNumQHTilesPerBlock].as_mad_aligned(num_m_rows, kHeadDim);
                copy_l1_to_l0a(l0a_tile, l1q[q_stage_idx], qh_padded_base, 0);
                copy_l1_to_l0a_mx(l0a_tile, l1_sf_q[q_stage_idx], qh_padded_base, 0, kHeadDim);
            }
            asc_sync_notify(PIPE_MTE1, PIPE_M, q_ready_event_idx);

            // Skip score tiles outside all query ranges.
            const auto is_tile_active = [&](uint32_t q_tile_base, uint32_t kv_idx, uint32_t kv_end) __aicore__ -> bool {
                for (uint32_t q_idx = q_tile_base; q_idx < min(q_tile_base + kNumQTokensPerTile, num_q_tokens_in_block); ++ q_idx) {
                    const uint32_t row = q_base + q_idx;
                    if constexpr (kIsPaged) {
                        if (kv_idx < scheduler.context_lens[row])
                            return true;
                    } else if (kv_idx < scheduler.cu_seq_len_k_end[row] and
                               scheduler.cu_seq_len_k_start[row] < kv_end) {
                        return true;
                    }
                }
                return false;
            };

            asc_sync_wait(PIPE_MTE1, PIPE_M, q_ready_event_idx);
            for (uint32_t kv_split_idx = 0; kv_split_idx < num_kv_splits; ++ kv_split_idx) {
                const uint32_t kv_idx = scheduler.get_kv_token_offset(kv_token_base, kv_split_idx);
                const uint32_t actual_kv = scheduler.get_num_kv_block_tokens(kv_token_base, kv_split_idx);
                const uint32_t issued_n = aligned(actual_kv, kNumVecElems);
                asc_sync_wait(PIPE_MTE1, PIPE_MTE2, event_t(kKVEventBase + kv_stage_idx));
                if constexpr (kIsPaged and kUseAscendKVLayout) {
                    if (actual_kv < issued_n)
                        fill_l1(l1kv[kv_stage_idx].template ptr<int16_t>(), static_cast<int16_t>(0),
                                1, ceil_div(issued_n, kPageSize) * kKVPageBytes / 32, 0);
                } else {
                    fill_mn_tail_block(l1kv[kv_stage_idx], actual_kv, issued_n);
                }
                if constexpr (kIsPaged) {
                    const asc_load_l2_cache_mode kv_load_hint = scheduler.has_multiple_q_blocks()
                        ? asc_load_l2_cache_mode::NORMAL_LAST_VICTIM : asc_load_l2_cache_mode::NOTALLOC_KEEP;
                    const uint32_t num_pages = ceil_div(actual_kv, kPageSize);
                    if constexpr (kIsPaged and kUseAscendKVLayout) {
                        asc_set_gm2l1_loop_size(1, 1);
                        asc_set_gm2l1_loop1_stride(0, 0);
                        asc_set_gm2l1_loop2_stride(0, 0);
                    }
                    for (uint32_t compact_page = 0; compact_page < num_pages; compact_page += 2) {
                        uint32_t first_page, page_gap;
                        const uint32_t num_batch = scheduler.get_physical_page_batch(
                            kv_token_base, kv_split_idx, compact_page, num_pages, first_page, page_gap);
                        const auto page_src = kv_t + scheduler.get_kv_page_offset_bytes(first_page);
                        if constexpr (kIsPaged and kUseAscendKVLayout) {
                            const auto page_dst = l1kv[kv_stage_idx].offset_bytes(compact_page * kKVPageBytes);
                            asc_copy_gm2l1_align(page_dst.template ptr<uint8_t>(), page_src.template ptr<uint8_t>(),
                                                 num_batch, kKVPageBytes, 0, 0, false, kv_load_hint,
                                                 page_gap * scheduler.kv_page_stride_bytes, kKVPageBytes);
                        } else {
                            const auto page_dst = l1kv[kv_stage_idx].offset_bytes(compact_page * kPageSize * 32u);
                            const uint32_t valid_rows = min(kPageSize, actual_kv - compact_page * kPageSize);
                            copy_gm_to_l1<kUseAscendKVLayout>(
                                page_dst, page_src, valid_rows, kHeadDim, kv_load_hint,
                                num_batch, kPageSize, page_gap * scheduler.kv_page_stride_bytes);
                        }
                    }
                } else {
                    const gm_ptr<int16_t, Major::MN> sf_kv_t(scheduler.get_kv_sf_stride(), reinterpret_cast<uintptr_t>(sf_kv));
                    copy_gm_to_l1(l1kv[kv_stage_idx], kv_t.index(kv_idx, 0), actual_kv, kHeadDim,
                                  asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
                    copy_gm_to_l1_mx(l1_sf_kv[kv_stage_idx], sf_kv_t.index(kv_idx, 0), actual_kv, kSFPairs,
                                     asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
                }
                asc_sync_notify(PIPE_MTE2, PIPE_MTE1, event_t(kKVEventBase + kv_stage_idx));
                asc_sync_wait(PIPE_MTE2, PIPE_MTE1, event_t(kKVEventBase + kv_stage_idx));

                asc_sync_wait(PIPE_M, PIPE_MTE1, event_t(kv_stage_idx % kNumL0BStages));
                const auto l0b_tile = l0b[kv_stage_idx % kNumL0BStages].as_mad_aligned(issued_n, kHeadDim);
                if constexpr (kIsPaged and kUseAscendKVLayout) {
                    for (uint32_t page_idx = 0; page_idx < ceil_div(issued_n, kPageSize); ++ page_idx) {
                        const auto page_src = l1kv[kv_stage_idx].offset_bytes(page_idx * kKVPageBytes);
                        const auto page_dst = l0b_tile.offset_bytes(page_idx * kPageSize * 32u);
                        asc_copy_l12l0b(page_dst.ptr(), page_src.ptr(), 0, 0,
                                        kPageSize / FRAC_MN, kHeadDim / get_frac_k<qk_dtype_t>(),
                                        kPageSize / FRAC_MN, issued_n / FRAC_MN);
                    }
                    asc_copy_l12l0b_mx(l0b_tile.addr / MX_ADDR_DIV,
                                      l1kv[kv_stage_idx].offset_bytes(kPageSize * kKVDataBytesPerToken).template ptr<fp8_e8m0_t>(),
                                      0, 0, ceil_div(issued_n, kPageSize), kPageSize * kSFPairs * sizeof(int16_t) / 32,
                                      kKVPageBytes / 32, kPageSize * kSFPairs * sizeof(int16_t) / 32);
                } else {
                    copy_l1_to_l0b(l0b_tile, l1kv[kv_stage_idx], 0, 0);
                    if constexpr (kIsPaged and !kUseAscendKVLayout)
                        wait_intra_block(PIPE_MTE1, (kv_stage_idx ^ 1u) & 1u, kSFIntraFlagBase + kv_stage_idx);
                    copy_l1_to_l0b_mx(l0b_tile, l1_sf_kv[kv_stage_idx], 0, 0, kHeadDim);
                    if constexpr (kIsPaged and !kUseAscendKVLayout)
                        set_intra_block(PIPE_MTE1, (kv_stage_idx ^ 1u) & 1u, kSFIntraFlagBase + kv_stage_idx);
                }
                asc_sync_notify(PIPE_MTE1, PIPE_M, event_t(kv_stage_idx % kNumL0BStages));
                asc_sync_wait(PIPE_MTE1, PIPE_M, event_t(kv_stage_idx % kNumL0BStages));

                for (uint32_t qh_tile_idx = 0; qh_tile_idx < num_qh_tiles_in_block; ++ qh_tile_idx) {
                    const uint32_t qh_base = qh_tile_idx * MAD_M;
                    const uint32_t q_tile_base = qh_base / kNumHeads;
                    if (!is_tile_active(q_tile_base, kv_idx, kv_idx + actual_kv))
                        continue;

                    const uint32_t num_m_rows = min(MAD_M, num_qh_rows_in_block - qh_base);
                    const auto l0c_tile = l0c[cd_stage_idx].as_mad_aligned(num_m_rows, issued_n);
                    const uint32_t accum_owner = ((num_active_tiles + kNumScoreStages - 1u) / kNumScoreStages) & 1u;
                    const uint32_t accum_stage_idx = num_active_tiles ? (num_active_tiles - 1u) % kNumScoreStages : 0;
                    mad(l0c_tile, l0a[(l0a_tile_base + qh_tile_idx) % kNumQHTilesPerBlock],
                        l0b_tile, num_m_rows, issued_n, kHeadDim, asc_unit_flag_mode::ENABLE_UPDATE, true);
                    if (!accum_stage_idx)
                        wait_intra_block(PIPE_FIX, accum_owner, 0);
                    const auto accum_tile = ub_accum[accum_stage_idx].as_mad_aligned(num_m_rows, issued_n);
                    copy_l0c_to_ub(accum_tile, l0c_tile, num_m_rows, issued_n, asc_dual_dst_mode::DUAL_DST_DISABLE,
                                   accum_owner, infer_quant_mode<bfloat16_t, float>(), true, false,
                                   asc_unit_flag_mode::ENABLE_UPDATE);
                    set_intra_block(PIPE_FIX, accum_owner, 0);
                    ++ num_active_tiles;
                    cd_stage_idx = (cd_stage_idx + 1) % kNumCDStages;
                }
                asc_sync_notify(PIPE_M, PIPE_MTE1, event_t(kv_stage_idx % kNumL0BStages));
                asc_sync_notify(PIPE_MTE1, PIPE_MTE2, event_t(kKVEventBase + kv_stage_idx));
                kv_stage_idx = (kv_stage_idx + 1) % kNumKVStages;
            }
            for (uint32_t stage_idx = 0; stage_idx < num_l0a_stages; ++ stage_idx)
                asc_sync_notify(PIPE_M, PIPE_MTE1, event_t(kNumL0BStages + (l0a_stage_idx + stage_idx) % kNumL0AStages));
            l0a_stage_idx = (l0a_stage_idx + num_l0a_stages) % kNumL0AStages;
            asc_sync_notify(PIPE_MTE1, PIPE_MTE2, event_t(kQEventBase + q_stage_idx));
            q_stage_idx = (q_stage_idx + 1) % kNumQStages;
        }

        // Drain credits and join both AIVs.
        for (uint32_t i = 0; i < kNumL0BStages + kNumL0AStages; ++ i)
            asc_sync_wait(PIPE_M, PIPE_MTE1, event_t(i));
        for (uint32_t i = 0; i < kNumQStages + kNumKVStages; ++ i)
            asc_sync_wait(PIPE_MTE1, PIPE_MTE2, event_t(i));
        for (uint32_t owner = 0; owner < 2; ++ owner)
            wait_intra_block(PIPE_FIX, owner, 0);
        for (uint32_t owner = 0; owner < 2; ++ owner)
            set_intra_block(PIPE_FIX, owner, 1);
        for (uint32_t owner = 0; owner < 2; ++ owner)
            wait_intra_block(PIPE_FIX, owner, 1);
    } else {
        const uint32_t sub_id = subblock_id;
        constexpr uint32_t kSFLoadEventIdx = kNumWeightStages;
        constexpr uint32_t kSFStoreEventBase = 4;
        static_assert(kSFStoreEventBase + kNumSFUBStages <= 8);
        if constexpr (kIsPaged and !kUseAscendKVLayout)
            set_flags<PIPE_MTE3, PIPE_MTE2, kNumSFUBStages, kSFLoadEventIdx>();
        uint32_t kv_stage_idx = 0;

        // Prefetch SF with an independent scheduler.
        auto sf_scheduler = scheduler;
        uint32_t sf_q_block_idx = 0, sf_kv_token_base = 0, num_sf_splits = 0, sf_split_idx = 0;
        uint32_t sf_num_pages[kNumSFUBStages] = {};
        struct QBlockInfo {
            PagedMQARequestInfo request;
            uint32_t q_block_idx, kv_token_base, num_splits;
        };
        QBlockInfo q_block_infos[kNumKVStages];
        const auto prefetch_sf_kv = [&](uint32_t kv_stage_idx) __aicore__ {
            if constexpr (kIsPaged and !kUseAscendKVLayout) {
                const uint32_t sf_stage_idx = kv_stage_idx / 2;
                if (sf_split_idx == num_sf_splits) {
                    if (!sf_scheduler.next_q_block(sf_q_block_idx, sf_kv_token_base, num_sf_splits)) {
                        // Empty slots publish no ready credit.
                        q_block_infos[kv_stage_idx].num_splits = 0;
                        if (sub_id == ((kv_stage_idx ^ 1u) & 1u))
                            sf_num_pages[sf_stage_idx] = 0;
                        return;
                    }
                    sf_split_idx = 0;
                }

                // Cache request metadata for consumption.
                q_block_infos[kv_stage_idx] = {sf_scheduler.request, sf_q_block_idx, sf_kv_token_base, num_sf_splits};

                // Both AIVs advance; only the owner loads SF.
                const uint32_t kv_split_idx = sf_split_idx++;
                const uint32_t num_pages = ceil_div(
                    sf_scheduler.get_num_kv_block_tokens(sf_kv_token_base, kv_split_idx), kPageSize);
                const auto pages = sf_scheduler.block_table +
                    static_cast<uint64_t>(sf_scheduler.request.q_token_start) * sf_scheduler.block_table_row_stride +
                    sf_scheduler.get_kv_token_offset(sf_kv_token_base, kv_split_idx) / kPageSize;
                const uintptr_t page_line = reinterpret_cast<uintptr_t>(pages) & ~uintptr_t{63};
                asc_datacache_preload(reinterpret_cast<__gm__ uint64_t*>(page_line), 0);
                if (reinterpret_cast<uintptr_t>(pages + num_pages - 1) - page_line >= 64)
                    asc_datacache_preload(reinterpret_cast<__gm__ uint64_t*>(page_line), 64);
                if (sub_id != ((kv_stage_idx ^ 1u) & 1u))
                    return;
                sf_num_pages[sf_stage_idx] = num_pages;
                const asc_load_l2_cache_mode sf_load_hint = sf_scheduler.has_multiple_q_blocks()
                    ? asc_load_l2_cache_mode::NORMAL_LAST_VICTIM : asc_load_l2_cache_mode::NOTALLOC_KEEP;
                asc_sync_wait(PIPE_MTE3, PIPE_MTE2, event_t(kSFLoadEventIdx + sf_stage_idx));
                for (uint32_t compact_page = 0; compact_page < num_pages; compact_page += 2) {
                    uint32_t first_page, page_gap;
                    const uint32_t num_batch = sf_scheduler.get_physical_page_batch(
                        sf_kv_token_base, kv_split_idx, compact_page, num_pages, first_page, page_gap);
                    const auto sf_page_src = reinterpret_cast<__gm__ int16_t*>(
                        reinterpret_cast<uintptr_t>(sf_kv) + sf_scheduler.get_kv_page_offset_bytes(first_page));
                    copy_gm_to_ub(ub_sf_kv[sf_stage_idx].ptr() + compact_page * kPageSize * kSFPairs,
                                  sf_page_src, num_batch, kPageSize * kSFPairs,
                                  page_gap * sf_scheduler.kv_page_stride_bytes, sf_load_hint);
                }
                asc_sync_notify(PIPE_MTE2, PIPE_V, event_t(kSFLoadEventIdx + sf_stage_idx));
            }
        };
        const auto publish_sf_kv = [&](uint32_t kv_stage_idx) __aicore__ {
            if constexpr (kIsPaged and !kUseAscendKVLayout) {
                if (sub_id != ((kv_stage_idx ^ 1u) & 1u))
                    return;
                const uint32_t sf_stage_idx = kv_stage_idx / 2;
                const uint32_t num_pages = sf_num_pages[sf_stage_idx];
                if (!num_pages)
                    return;
                asc_sync_wait(PIPE_MTE2, PIPE_V, event_t(kSFLoadEventIdx + sf_stage_idx));
                if constexpr (!kUseAscendKVLayout and kSFPairs == 2)
                    vf_mqa_logits_pack_scales(ub_sf_kv[sf_stage_idx].ptr(), num_pages * kPageSize * kSFPairs);
                asc_sync_notify(PIPE_V, PIPE_MTE3, event_t(kSFStoreEventBase + sf_stage_idx));
                asc_sync_wait(PIPE_V, PIPE_MTE3, event_t(kSFStoreEventBase + sf_stage_idx));
                wait_intra_block(PIPE_MTE3, sub_id, kSFIntraFlagBase + kv_stage_idx);
                asc_copy_ub2l1(l1_sf_kv[kv_stage_idx].ptr(), ub_sf_kv[sf_stage_idx].ptr(),
                               num_pages * kPageSize * kSFPairs * sizeof(int16_t));
                set_intra_block(PIPE_MTE3, sub_id, kSFIntraFlagBase + kv_stage_idx);
                asc_sync_notify(PIPE_MTE3, PIPE_MTE2, event_t(kSFLoadEventIdx + sf_stage_idx));
            }
        };
        if constexpr (kIsPaged and !kUseAscendKVLayout) {
            for (uint32_t stage_idx = 0; stage_idx < kNumKVStages; ++ stage_idx)
                prefetch_sf_kv(stage_idx);
            for (uint32_t stage_idx = 0; stage_idx < kNumKVStages; ++ stage_idx)
                publish_sf_kv(stage_idx);
        }

        auto scratch = ub_logits_head.ptr();
        if constexpr (kIsPaged) {
            // Empty rows have no score tile. Assign count writes independently
            // and use four-byte DMA so adjacent AIVs never share a scalar store.
            if (candidates.scores) {
                auto count = reinterpret_cast<__ubuf__ int32_t*>(scratch);
                for (uint32_t row = 2 * core_id + sub_id; row < scheduler.num_q_tokens; row += 64) {
                    fill_count(count, ceil_div(scheduler.get_kv_token_end(row), 8u));
                    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
                    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
                    copy_ub_to_gm(candidates.counts + row, count, 1, 1, 0);
                    asc_sync_notify(PIPE_MTE3, PIPE_V, EVENT_ID0);
                    asc_sync_wait(PIPE_MTE3, PIPE_V, EVENT_ID0);
                }
            }
        }
        struct LogitsStore {
            __gm__ bfloat16_t* dst;
            __gm__ bfloat16_t* block_dst;
            uint32_t src_offset, num_elems;
        };
        LogitsStore pending_logits_stores[kNumScoreStages * kNumQTokensPerTile];
        uint32_t num_pending_logits_stores = 0, pending_batch_idx = 0, logits_batch_idx = 0;
        const auto store_pending_logits = [&]() __aicore__ {
            auto pending_logits = ub_logits[pending_batch_idx * kNumScoreStages].ptr();
            for (uint32_t store_idx = 0; store_idx < num_pending_logits_stores; ++ store_idx) {
                const auto store = pending_logits_stores[store_idx];
                if (!store.num_elems)
                    continue;
                if constexpr (kIsPaged) {
                    if (candidates.scores) {
                        auto packed = ub_blocks[pending_batch_idx * kNumScoreStages].ptr() + store_idx * kBlocksPerSplit;
                        copy_ub_to_gm(store.block_dst, packed, 1, ceil_div(store.num_elems, 8u), 0);
                    }
                }
                auto src = pending_logits + store_idx * SPLIT_KV + store.src_offset;
                const uint32_t num_prefix_elems = min(
                    store.num_elems, (kLogitsAlignElems - (store.src_offset & (kLogitsAlignElems - 1))) & (kLogitsAlignElems - 1));
                if (num_prefix_elems) {
                    asc_sync_notify(PIPE_MTE3, PIPE_V, EVENT_ID1);
                    asc_sync_wait(PIPE_MTE3, PIPE_V, EVENT_ID1);
                    vf_mqa_logits_stage_head(scratch, src);
                    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID1);
                    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID1);
                    asc_copy_ub2gm_align(store.dst, scratch, 1, num_prefix_elems * sizeof(bfloat16_t),
                                         asc_store_l2_cache_mode::NOTALLOC_CLEAN,
                                         num_prefix_elems * sizeof(bfloat16_t), num_prefix_elems * sizeof(bfloat16_t));
                }
                if (num_prefix_elems < store.num_elems) {
                    const uint32_t num_bytes = (store.num_elems - num_prefix_elems) * sizeof(bfloat16_t);
                    asc_copy_ub2gm_align(store.dst + num_prefix_elems, src + num_prefix_elems, 1, num_bytes,
                                         asc_store_l2_cache_mode::NOTALLOC_CLEAN, num_bytes, num_bytes);
                }
            }
        };

        // Cache weights per score stage.
        constexpr uint32_t kNumWeightTiles = kNumScoreStages;
        static_assert(kNumWeightTiles <= kNumWeightStages * kNumQHTilesPerBlock);
        uint32_t weight_queries[kNumWeightTiles];
        for (uint32_t i = 0; i < kNumWeightTiles; ++ i)
            weight_queries[i] = 0xffffffffu;

        set_intra_block(PIPE_MTE3, sub_id, 0);
        asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID1);

        uint32_t num_active_tiles = 0, num_score_tiles = 0;
        struct TileInfo {
            uint32_t q_idx, num_q_tokens_in_tile, weight_idx, kv_idx, actual_kv, issued_n;
        };
        TileInfo tile_desc[kNumScoreStages];
        uint32_t score_reversed_pairs[kNumScoreStages];

        const auto consume_score_tiles = [&]() __aicore__ {
            if (!num_score_tiles)
                return;

            // Protect prior VF reads before prefetching weights.
            asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID1);
            for (uint32_t stage_idx = 0; stage_idx < num_score_tiles; ++ stage_idx) {
                auto& desc = tile_desc[stage_idx];
                const uint32_t weight_idx = stage_idx;
                if (weight_queries[weight_idx] != desc.q_idx) {
                    auto weight = ub_weights.ptr() + weight_idx * kNumQTokensPerTile * kWeightStride;
                    asc_copy_gm2ub_align(weight, weights.index(desc.q_idx, 0).ptr(), desc.num_q_tokens_in_tile,
                                         kNumHeads * sizeof(bfloat16_t), 0, 0, false, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,
                                         weights.stride_outer * sizeof(bfloat16_t), kWeightStride * sizeof(bfloat16_t));
                    weight_queries[weight_idx] = desc.q_idx;
                }
                desc.weight_idx = weight_idx;
            }

            // Wait for weights and all scores.
            for (uint32_t stage_idx = 0; stage_idx < num_score_tiles; ++ stage_idx)
                wait_intra_block(PIPE_MTE2, sub_id, 0);
            asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
            asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
            asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID2);

            for (uint32_t stage_idx = 0; stage_idx < num_score_tiles; ++ stage_idx) {
                const auto desc = tile_desc[stage_idx];
                uint32_t reversed_pairs = 0;
                if constexpr (kIsPaged)
                    reversed_pairs = score_reversed_pairs[stage_idx];

                auto weight = ub_weights.ptr() + desc.weight_idx * kNumQTokensPerTile * kWeightStride;
                auto lines = ub_logits[logits_batch_idx * kNumScoreStages + stage_idx].ptr();
                for (uint32_t q_token_idx = 0; q_token_idx < desc.num_q_tokens_in_tile;)
                    q_token_idx += mqa_logits_reduce_queries<kPageSize, kNumQTokensPerTile, kNumHeads, SPLIT_KV>(
                        ub_accum[stage_idx].ptr(), weight, lines + q_token_idx * SPLIT_KV,
                        q_token_idx, desc.num_q_tokens_in_tile, desc.issued_n, reversed_pairs);
                if constexpr (kIsPaged) {
                    if (candidates.scores) {
                        auto packed = ub_blocks[logits_batch_idx * kNumScoreStages + stage_idx].ptr();
                        for (uint32_t i = 0; i < desc.num_q_tokens_in_tile; ++i) {
                            const uint32_t end = scheduler.get_kv_token_end(desc.q_idx + i);
                            if (end <= desc.kv_idx)
                                continue;
                            const uint32_t valid = min(desc.actual_kv, end - desc.kv_idx);
                            block_max_8(packed + i * kBlocksPerSplit, lines + i * SPLIT_KV, ub_max.ptr(),
                                        valid, desc.kv_idx / 8, (end - 1) / 8);
                        }
                    }
                }
            }

            // Release weights, store prior logits, and return score credits.
            asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID1);
            asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID2);
            store_pending_logits();
            asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
            asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
            set_intra_block(PIPE_MTE3, sub_id, 0);

            // Defer this batch's output until the next batch or exit.
            for (uint32_t stage_idx = 0; stage_idx < num_score_tiles; ++ stage_idx) {
                const auto desc = tile_desc[stage_idx];
                for (uint32_t q_token_idx = 0; q_token_idx < kNumQTokensPerTile; ++ q_token_idx) {
                    auto& store = pending_logits_stores[stage_idx * kNumQTokensPerTile + q_token_idx];
                    store.num_elems = 0;
                    const uint32_t q_idx = desc.q_idx + q_token_idx;
                    if (q_token_idx >= desc.num_q_tokens_in_tile)
                        continue;

                    const uint32_t kv_token_begin = scheduler.get_kv_token_begin(q_idx), kv_token_end = scheduler.get_kv_token_end(q_idx);
                    const uint32_t begin = max(desc.kv_idx, kv_token_begin), end = min(desc.kv_idx + desc.actual_kv, kv_token_end);
                    store.num_elems = end > begin ? end - begin : 0;
                    store.src_offset = begin - desc.kv_idx;
                    store.dst = logits.index(q_idx, begin - kv_token_begin).ptr();
                    if constexpr (kIsPaged) {
                        if (candidates.scores && store.num_elems)
                            store.block_dst = candidates.scores + q_idx * candidates.stride + begin / 8;
                    }
                }
            }

            num_pending_logits_stores = num_score_tiles * kNumQTokensPerTile;
            pending_batch_idx = logits_batch_idx;
            logits_batch_idx ^= 1;
            num_score_tiles = 0;
        };

        bool drain = false;
        while (!drain) {
            if constexpr (kIsPaged and !kUseAscendKVLayout) {
                const auto& desc = q_block_infos[kv_stage_idx];
                drain = desc.num_splits == 0;
                if (!drain) {
                    scheduler.request = desc.request;
                    q_block_idx = desc.q_block_idx;
                    kv_token_base = desc.kv_token_base;
                    num_kv_splits = desc.num_splits;
                }
            } else {
                drain = !scheduler.next_q_block(q_block_idx, kv_token_base, num_kv_splits);
            }

            const uint32_t q_base = drain ? 0 : scheduler.get_q_base(q_block_idx);
            const uint32_t num_q_tokens = drain ? 0 : scheduler.get_num_q_tokens_in_block(q_block_idx);
            const uint32_t num_tiles = ceil_div(num_q_tokens * kNumHeads, MAD_M);

            for (uint32_t kv_split_idx = 0; kv_split_idx < (drain ? 1u : num_kv_splits); ++ kv_split_idx) {
                uint32_t kv_idx = 0, actual_kv = 0, issued_n = 0, reversed_pairs = 0;
                if (!drain) {
                    if constexpr (kIsPaged and !kUseAscendKVLayout)
                        prefetch_sf_kv(kv_stage_idx);
                    kv_idx = scheduler.get_kv_token_offset(kv_token_base, kv_split_idx);
                    actual_kv = scheduler.get_num_kv_block_tokens(kv_token_base, kv_split_idx);
                    issued_n = aligned(actual_kv, kNumVecElems);
                    if constexpr (kIsPaged) {
                        const uint32_t num_pages = ceil_div(actual_kv, kPageSize);
                        for (uint32_t compact_page = 0; compact_page + 1 < num_pages; compact_page += 2)
                            reversed_pairs |= static_cast<uint32_t>(scheduler.get_physical_page(kv_token_base, kv_split_idx, compact_page) >
                                scheduler.get_physical_page(kv_token_base, kv_split_idx, compact_page + 1)) << (compact_page / 2);
                    }
                }

                // Consume full and final partial batches here.
                for (uint32_t tile_idx = 0; tile_idx < (drain ? 1u : num_tiles); ++ tile_idx) {
                    if (!drain) {
                        bool active = false;
                        for (uint32_t q_token_idx = tile_idx * kNumQTokensPerTile; q_token_idx < min(num_q_tokens, tile_idx * kNumQTokensPerTile + kNumQTokensPerTile); ++ q_token_idx)
                            active |= kv_idx < scheduler.get_kv_token_end(q_base + q_token_idx)
                                and scheduler.get_kv_token_begin(q_base + q_token_idx) < kv_idx + actual_kv;
                        if (!active)
                            continue;

                        const uint32_t owner = ((num_active_tiles + kNumScoreStages - 1u) / kNumScoreStages) & 1u;
                        ++ num_active_tiles;
                        if (owner != sub_id)
                            continue;

                        if constexpr (kIsPaged)
                            score_reversed_pairs[num_score_tiles] = reversed_pairs;
                        tile_desc[num_score_tiles++] = {
                            q_base + tile_idx * kNumQTokensPerTile,
                            min(kNumQTokensPerTile, num_q_tokens - tile_idx * kNumQTokensPerTile),
                            tile_idx, kv_idx, actual_kv, issued_n};
                        if (num_score_tiles != kNumScoreStages and num_active_tiles != 1u)
                            continue;
                    }
                    consume_score_tiles();
                }

                if (!drain) {
                    if constexpr (kIsPaged and !kUseAscendKVLayout)
                        publish_sf_kv(kv_stage_idx);
                    kv_stage_idx = (kv_stage_idx + 1) % kNumKVStages;
                }
            }
        }

        asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID1);

        // Flush local logits before joining the other AIV.
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID2);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID2);
        store_pending_logits();

        if constexpr (kIsPaged and !kUseAscendKVLayout) {
            // Drain SF credits returned by AIC.
            for (uint32_t i = 0; i < kNumKVStages; ++ i)
                if (sub_id == ((i ^ 1u) & 1u))
                    wait_intra_block(PIPE_MTE3, sub_id, kSFIntraFlagBase + i);
            for (uint32_t i = 0; i < kNumSFUBStages; ++ i)
                asc_sync_wait(PIPE_MTE3, PIPE_MTE2, event_t(kSFLoadEventIdx + i));
        }

        wait_intra_block(PIPE_V, sub_id, 1);
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID2);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID2);
        set_intra_block(PIPE_MTE3, sub_id, 1);
        asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);
        asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
    }
}

template <
    bool kIsFP4,
    uint32_t kNumHeads, uint32_t kHeadDim,
    uint32_t SPLIT_KV, uint32_t kMadM, uint32_t kNumCDStages,
    uint32_t kNumQStages, uint32_t kNumKVStages,
    uint32_t kNumCores
>
__aicore__ inline void mqa_logits_impl(
    uint32_t num_q_tokens, uint32_t num_kv_tokens,
    gm_ptr<uint8_t, Major::K> q, gm_ptr<uint8_t, Major::K> kv,
    __gm__ int16_t* sf_q, __gm__ int16_t* sf_kv,
    gm_ptr<bfloat16_t, Major::K> weights,
    gm_ptr<bfloat16_t, Major::K> logits,
    __gm__ uint32_t* cu_seq_len_k_start, __gm__ uint32_t* cu_seq_len_k_end, uint32_t core_id, uint32_t subblock_id
) {
    asc_init();
    constexpr uint32_t kNumQTokensPerBlock = 8 * kMadM / kNumHeads;
    const auto make_scheduler = [&](uint32_t core_id) __aicore__ {
        return MQALogitsScheduler<kNumQTokensPerBlock, SPLIT_KV, kNumCores>(
            core_id, num_q_tokens, num_kv_tokens, cu_seq_len_k_start, cu_seq_len_k_end, kNumHeads);
    };
    mqa_logits_core_impl<kIsFP4, kNumHeads, kHeadDim, SPLIT_KV, kMadM, kNumCDStages,
                         kNumQStages, kNumKVStages,
                         0u, false, decltype(make_scheduler)>(
        q, kv, sf_q, sf_kv, weights, logits, make_scheduler, core_id, subblock_id);
}

template <
    bool kIsFP4,
    uint32_t kNumHeads, uint32_t kHeadDim,
    uint32_t kPageSize,
    uint32_t SPLIT_KV, uint32_t kMadM, uint32_t kNumCDStages,
    uint32_t kNumQStages, uint32_t kNumKVStages,
    bool kUseAscendKVLayout
>
__aicore__ inline void paged_mqa_logits_impl(
    uint32_t num_q_tokens,
    uint32_t block_table_row_stride, uint64_t kv_page_stride_bytes,
    gm_ptr<uint8_t, Major::K> q, __gm__ int16_t* sf_q,
    gm_ptr<uint8_t, Major::K> fused_kv,
    gm_ptr<bfloat16_t, Major::K> weights,
    gm_ptr<bfloat16_t, Major::K> logits,
    __gm__ uint32_t* context_lens, __gm__ uint32_t* block_table,
    __gm__ uint32_t* indices, __gm__ uint32_t* metadata, uint32_t core_id, uint32_t subblock_id, CandidateOutput candidates
) {
    static_assert(kPageSize == 64 or kPageSize == 128, "Paged MQA logits supports PAGE_SIZE=64/128");
    static_assert(SPLIT_KV % kPageSize == 0, "SPLIT_KV must contain complete pages");
    static_assert(SPLIT_KV / kPageSize <= 8, "Page reorder supports at most four page pairs");
    asc_init();

    // Both halves of a mixed block must see the same freshly published boundaries.
    dcci(reinterpret_cast<__gm__ void*>(metadata), cache_line_t::ENTIRE_DATA_CACHE);
    const auto kv = fused_kv;
    const auto sf_kv = (fused_kv + kPageSize * fused_kv.stride_outer).template ptr<int16_t>();

    constexpr uint32_t kNumQTokensPerBlock = 8 * (kMadM <= 64 ? kMadM : 64) / kNumHeads;
    const auto make_scheduler = [&](uint32_t core_id) __aicore__ {
        auto scheduler = PagedMQALogitsScheduler<kNumQTokensPerBlock, SPLIT_KV, kPageSize, kNumHeads>(
            core_id, num_q_tokens, context_lens, indices, metadata, block_table,
            block_table_row_stride, kv_page_stride_bytes);
        return scheduler;
    };
    mqa_logits_core_impl<kIsFP4, kNumHeads, kHeadDim, SPLIT_KV, kMadM, kNumCDStages,
                         kNumQStages, kNumKVStages,
                         kPageSize, kUseAscendKVLayout, decltype(make_scheduler)>(
        q, kv, sf_q, sf_kv, weights, logits, make_scheduler, core_id, subblock_id, candidates);
}

} // namespace deep_gemm

namespace deep_gemm {

using namespace layout::sparse_mqa_logits;

template <uint32_t kSparseBlockKV>
__aicore__ constexpr uint32_t get_num_kv_split_blocks(uint32_t num_blocks, uint32_t kv_split_idx) {
    constexpr uint32_t kBlocksPerSplitKV = kSplitKV / kSparseBlockKV;
    const uint32_t begin = kv_split_idx * kBlocksPerSplitKV;
    const uint32_t remaining = begin < num_blocks ? num_blocks - begin : 0;
    return remaining < kBlocksPerSplitKV ? remaining : kBlocksPerSplitKV;
}

template <uint32_t kSparseBlockKV, uint32_t kNumHeads, bool kIsFP4, bool kConvert = false>
__aicore__ inline void sparse_mqa_logits_reduce_select(
    __ubuf__ bfloat16_t* score, __ubuf__ bfloat16_t* weights, __ubuf__ bfloat16_t* logits,
    uint32_t issued_n, uint32_t num_queries,
    uint32_t mask0_lo, uint32_t mask0_hi, uint32_t mask1_lo, uint32_t mask1_hi,
    __ubuf__ uint32_t* data_src = nullptr, __ubuf__ uint32_t* data_dst = nullptr, __ubuf__ uint16_t* sf_dst = nullptr
) {
    const auto reduce = [&](auto num_elems) __aicore__ {
        constexpr uint32_t kNumElems = decltype(num_elems)::value;
        if (num_queries == 2)
            vf_sparse_mqa_logits_reduce_select<kSparseBlockKV, kNumElems, kNumHeads, 2, kConvert && kIsFP4, kConvert>(
                score, weights, logits, mask0_lo, mask0_hi, mask1_lo, mask1_hi, data_src, data_dst, sf_dst);
        else
            vf_sparse_mqa_logits_reduce_select<kSparseBlockKV, kNumElems, kNumHeads, 1, kConvert && kIsFP4, kConvert>(
                score, weights, logits, mask0_lo, mask0_hi, 0, 0, data_src, data_dst, sf_dst);
    };
    constexpr uint32_t kNumVecElems = asc_get_vf_len() / sizeof(bfloat16_t);
    switch (issued_n / kNumVecElems) {
        case 1: reduce(std::integral_constant<uint32_t, kNumVecElems>{}); break;
        case 2: reduce(std::integral_constant<uint32_t, 2 * kNumVecElems>{}); break;
        case 3: reduce(std::integral_constant<uint32_t, 3 * kNumVecElems>{}); break;
        case 4: reduce(std::integral_constant<uint32_t, 4 * kNumVecElems>{}); break;
        default: ascendc_assert(false, "Unsupported issued_n for sparse MQA logits reduction");
    }
}

// Stage token-major DATA and scales for NZ/MX conversion.
// Upstream marks this noinline. Under PyPTO's persistent loader that out-of-line copy
// is linked ahead of kernel_entry (which must start at .text byte 0), so it folds in.
template <uint32_t kSparseBlockKV, bool kIsFP4>
__aicore__ __attribute__((always_inline)) inline void sparse_mqa_logits_gather_kv_aiv(
    __gm__ uint32_t* physical_kv_token_starts, ub_ptr<uint8_t> data, __ubuf__ uint8_t* scales,
    gm_ptr<uint8_t> kv, __gm__ int16_t* kv_sf, uint32_t kv_block_offset,
    uint32_t num_blocks, uint32_t num_kv_tokens
) {
    constexpr uint32_t kDataBytes = kHeadDim / (kIsFP4 ? 2 : 1);
    constexpr uint32_t kBlockDataBytes = kSparseBlockKV * kDataBytes, kBlockSFBytes = kSparseBlockKV * kSparseSFBytes;
    auto* scale_base = reinterpret_cast<__gm__ uint8_t*>(kv_sf);
    auto* data_dst = reinterpret_cast<__ubuf__ uint8_t*>(data.addr);
    // Sorted union blocks place all incomplete blocks at the end.
    uint32_t num_full_blocks = num_blocks;
    while (num_full_blocks &&
           static_cast<uint64_t>(physical_kv_token_starts[kv_block_offset + num_full_blocks - 1]) + kSparseBlockKV > num_kv_tokens)
        -- num_full_blocks;

    if constexpr (kIsFP4) {
        #pragma unroll 2
        for (uint32_t block_idx = 0; block_idx + 1 < num_full_blocks; block_idx += 2) {
            const uint32_t first = physical_kv_token_starts[kv_block_offset + block_idx];
            const uint32_t next = physical_kv_token_starts[kv_block_offset + block_idx + 1];
            copy_gm_to_ub(scales + block_idx * kBlockSFBytes, scale_base + static_cast<uint64_t>(first) * kSparseSFBytes,
                          2, kBlockSFBytes, static_cast<uint64_t>(next - first) * kSparseSFBytes, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
        }
    }
    uint32_t block_idx = 0;
    #pragma unroll 2
    for (; block_idx + 1 < num_full_blocks; block_idx += 2) {
        const uint32_t first = physical_kv_token_starts[kv_block_offset + block_idx];
        const uint32_t next = physical_kv_token_starts[kv_block_offset + block_idx + 1];
        copy_gm_to_ub(data_dst + block_idx * kBlockDataBytes, kv.ptr() + static_cast<uint64_t>(first) * kDataBytes,
                      2, kBlockDataBytes, static_cast<uint64_t>(next - first) * kDataBytes, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
        if constexpr (!kIsFP4)
            copy_gm_to_ub(scales + block_idx * kBlockSFBytes, scale_base + static_cast<uint64_t>(first) * kSparseSFBytes,
                          2, kBlockSFBytes, static_cast<uint64_t>(next - first) * kSparseSFBytes, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
    }
    for (; block_idx < num_blocks; ++ block_idx) {
        const uint32_t first = physical_kv_token_starts[kv_block_offset + block_idx];
        const uint32_t valid = min(kSparseBlockKV, num_kv_tokens - first);
        copy_gm_to_ub(data_dst + block_idx * kBlockDataBytes, kv.ptr() + static_cast<uint64_t>(first) * kDataBytes,
                      1, valid * kDataBytes, 0, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
        copy_gm_to_ub(scales + block_idx * kBlockSFBytes, scale_base + static_cast<uint64_t>(first) * kSparseSFBytes,
                      1, valid * kSparseSFBytes, 0, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
    }
}

template <bool kIsFP4, uint32_t kNumHeads, uint32_t kSparseBlockKV>
__aicore__ inline void sparse_mqa_logits_impl(
    gm_ptr<uint8_t, Major::K> q, gm_ptr<uint8_t, Major::K> kv, __gm__ int16_t* kv_sf,
    __gm__ int16_t* sf_q,
    gm_ptr<bfloat16_t, Major::K> weights, gm_ptr<bfloat16_t, Major::K> logits,
    __gm__ uint32_t* metadata, uint32_t num_kv_tokens, uint32_t core_id, uint32_t subblock_id
) {
    AscendC::InitSocState();
    static_assert(kSparseBlockKV == 8 || kSparseBlockKV == 16);
    // The persistent core can retain headers, schedule and split records from a previous use of this buffer.
    dcci(reinterpret_cast<__gm__ void*>(metadata), cache_line_t::ENTIRE_DATA_CACHE);
    const auto metadata_header = reinterpret_cast<__gm__ MetadataHeader*>(metadata);
    const uint32_t num_max_sparse_blocks = metadata_header->num_max_sparse_blocks;
    auto* metadata_base = reinterpret_cast<__gm__ uint8_t*>(metadata);
    const auto q_block_headers = reinterpret_cast<__gm__ QBlockHeader*>(metadata_base + kMetadataAlignmentBytes);
    const auto physical_kv_token_starts = reinterpret_cast<__gm__ uint32_t*>(metadata_base + metadata_header->physical_blocks_offset);
    const auto kv_split_outputs = reinterpret_cast<__gm__ QBlockSplitKVOutputInfo*>(metadata_base + metadata_header->kv_split_outputs_offset);
    const auto schedule = reinterpret_cast<__gm__ ScheduleBoundary*>(metadata_base + metadata_header->schedule_offset);
    constexpr uint32_t kNumVecElems = asc_get_vf_len() / sizeof(bfloat16_t);
    static_assert(kNumHeads >= 4 && kNumHeads <= kNumMaxHeads && kNumHeads % 4 == 0);
    constexpr uint32_t kHeadPitch = aligned(kNumHeads, FRAC_MN);
    constexpr uint32_t kBlocksPerSplitKV = kSplitKV / kSparseBlockKV;
    constexpr uint32_t kMMAHeads = kNumQueriesPerMMA * kHeadPitch;
    constexpr uint32_t kGatherRows = kSplitKV / 2;
    constexpr uint32_t kSFPairs = kHeadDim / MX_SF_DIVISOR;
    constexpr uint32_t kDataBytes = kHeadDim / (kIsFP4 ? 2 : 1);
    using qk_dtype_t = std::conditional_t<kIsFP4, float4_e2m1x2_t, float8_e4m3_t>;

    constexpr uint32_t kNumKVStages = 4;
    constexpr uint32_t kNumL0CStages = 2;
    constexpr uint32_t kNumLogitsStages = 3;
    constexpr uint32_t kNumWeightStages = kNumQueriesPerMMA;
    constexpr ub_ptr<bfloat16_t> ub_score(kMMAHeads, kSplitKV, 0);
    constexpr uint32_t kGatherStageBytes = kGatherRows * (kDataBytes + kSparseSFBytes) + (kGatherRows + 1) * kDataBytes;
    constexpr uint32_t kFixedUBBytes = (kNumWeightStages * kHeadPitch +
                                        kNumLogitsStages * kNumQueriesPerMMA * kSplitKV) * sizeof(bfloat16_t) + asc_get_vf_len();
    // Reserve two scores, prefer double-buffered gather, then use spare UB for a third score.
    constexpr uint32_t kNumGatherStages = ub_score.offset(2) + kFixedUBBytes + 2 * kGatherStageBytes <= kSparseUBBytes ? 2 : 1;
    constexpr uint32_t kNumScoreStages = ub_score.offset(3) + kFixedUBBytes + kNumGatherStages * kGatherStageBytes <= kSparseUBBytes ? 3 : 2;
    constexpr uint32_t kGatherEventBase = kNumLogitsStages + 1;
    constexpr uint32_t kGatherNDEventBase = kNumWeightStages;
    static_assert(kGatherEventBase + kNumGatherStages <= 8);
    static_assert(kGatherNDEventBase + kNumGatherStages <= 8);

    constexpr l1_ptr<qk_dtype_t, Major::K> l1q(kMMAHeads, kHeadDim, 0);
    constexpr l1_ptr<qk_dtype_t, Major::K> l1kv(kSplitKV, kHeadDim, l1q.offset(kNumMMAsPerQBlock));
    constexpr l1_ptr<int16_t> l1_sf_q(kMMAHeads, kSFPairs, l1kv.offset(kNumKVStages));
    constexpr l1_ptr<int16_t> l1_sf_kv(kSplitKV, kSFPairs, l1_sf_q.offset(kNumMMAsPerQBlock));
    constexpr l0a_ptr<qk_dtype_t> l0a(kMMAHeads, kHeadDim);
    constexpr l0b_ptr<qk_dtype_t> l0b(kSplitKV, kHeadDim);
    constexpr l0c_ptr<float> l0c(kMMAHeads, kSplitKV);

    constexpr ub_ptr<bfloat16_t> ub_weights(1, kHeadPitch, ub_score.offset(kNumScoreStages));
    constexpr ub_ptr<bfloat16_t> ub_selected_logits(kNumQueriesPerMMA, kSplitKV, ub_weights.offset(kNumWeightStages));
    constexpr ub_ptr<uint8_t> ub_gather_nd(kGatherRows, kDataBytes + kSparseSFBytes, ub_selected_logits.offset(kNumLogitsStages));
    constexpr ub_ptr<uint8_t> ub_kv_nz(kGatherRows + 1, kDataBytes, ub_gather_nd.offset(kNumGatherStages) + asc_get_vf_len());
    static_assert(ub_kv_nz.offset(kNumGatherStages) <= kSparseUBBytes);
    static_assert(l1_sf_kv.offset(kNumKVStages) <= L1SizeBytes);
    static_assert(l0a.offset(kNumMMAsPerQBlock) <= L0ASizeBytes);
    static_assert(l0b.offset(1) <= L0BSizeBytes);
    static_assert(l0c.offset(kNumL0CStages) <= L0CSizeBytes);

    SparseMQALogitsScheduler<kSparseBlockKV> scheduler(core_id, q_block_headers, schedule);
    SparseMQALogitsTask task;
    uint32_t kv_stage_idx = 0;
    if ASCEND_IS_AIC {
        asc_set_mmad_direction_n();
        const gm_ptr<qk_dtype_t, Major::K> q_t(q.stride_outer, q.addr, q.stride_batch);
        const gm_ptr<int16_t> sf_q_t(kSFPairs, reinterpret_cast<uintptr_t>(sf_q));
        set_flags<PIPE_M, PIPE_MTE1, 2>();
        set_flags<PIPE_MTE1, PIPE_MTE2, kNumMMAsPerQBlock>();
        for (uint32_t sub_idx = 0; sub_idx < 2; ++ sub_idx)
            for (uint32_t stage_idx = 0; stage_idx < kNumKVStages; ++ stage_idx)
                set_intra_block(PIPE_MTE1, sub_idx, 4);
        uint32_t l0c_stage_idx = 0;
        while (scheduler.next(task)) {
            const uint32_t num_kv_splits = task.kv_split_end - task.kv_split_begin;
            const uint32_t num_merged_kv_blocks = q_block_headers[task.query_begin].num_merged_kv_blocks;
            const uint32_t num_mmas = ceil_div(task.num_q_block_queries, kNumQueriesPerMMA);
            for (uint32_t mma_idx = 0; mma_idx < num_mmas; ++ mma_idx) {
                const uint32_t mma_q_token_base = task.query_begin + mma_idx * kNumQueriesPerMMA;
                const uint32_t num_queries = min(kNumQueriesPerMMA, task.num_q_block_queries - mma_idx * kNumQueriesPerMMA);
                const uint32_t num_qh_rows = num_queries * kHeadPitch;
                const auto q_tile = l1q[mma_idx].as_mad_aligned(kMMAHeads, kHeadDim);
                asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(mma_idx));
                if constexpr (kNumHeads == kHeadPitch) {
                    copy_gm_to_l1(q_tile, q_t.index(mma_q_token_base * kNumHeads, 0), num_qh_rows, kHeadDim,
                                  asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
                    copy_gm_to_l1_mx(l1_sf_q[mma_idx], sf_q_t.index(mma_q_token_base * kNumHeads, 0),
                                     num_qh_rows, kSFPairs, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
                } else {
                    for (uint32_t query_idx = 0; query_idx < num_queries; ++ query_idx) {
                        const l1_ptr<qk_dtype_t> dst_q(kMMAHeads, kHeadDim, q_tile.addr + query_idx * kHeadPitch * 32);
                        const l1_ptr<int16_t> dst_sf(kMMAHeads, kSFPairs, l1_sf_q[mma_idx].addr + query_idx * kHeadPitch * 4);
                        fill_mn_tail_block(dst_q, kNumHeads, kHeadPitch);
                        copy_gm_to_l1(dst_q, q_t.index((mma_q_token_base + query_idx) * kNumHeads, 0), kNumHeads, kHeadDim,
                                      asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
                        copy_gm_to_l1_mx(dst_sf, sf_q_t.index((mma_q_token_base + query_idx) * kNumHeads, 0),
                                         kNumHeads, kSFPairs, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
                    }
                }
                asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(mma_idx));
                asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(mma_idx));
                if (mma_idx == 0)
                    asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(1));
                const auto l0a_tile = l0a[mma_idx].as_mad_aligned(num_qh_rows, kHeadDim);
                copy_l1_to_l0a(l0a_tile, q_tile, 0, 0);
                copy_l1_to_l0a_mx(l0a_tile, l1_sf_q[mma_idx], 0, 0, kHeadDim);
            }
            asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>(1));
            asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(1));
            for (uint32_t kv_split_idx = 0; kv_split_idx < num_kv_splits; ++ kv_split_idx) {
                const uint32_t issued_n = aligned(
                    get_num_kv_split_blocks<kSparseBlockKV>(num_merged_kv_blocks, task.kv_split_begin + kv_split_idx) * kSparseBlockKV, kNumVecElems);
                wait_intra_block(PIPE_MTE1, 0, 3);
                wait_intra_block(PIPE_MTE1, 1, 3);
                asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(0));
                const auto l0b_tile = l0b.as_mad_aligned(issued_n, kHeadDim);
                copy_l1_to_l0b(l0b_tile, l1kv[kv_stage_idx], 0, 0);
                copy_l1_to_l0b_mx(l0b_tile, l1_sf_kv[kv_stage_idx], 0, 0, kHeadDim);
                set_intra_block(PIPE_MTE1, 0, 4);
                set_intra_block(PIPE_MTE1, 1, 4);
                asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>(0));
                asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(0));
                for (uint32_t mma_idx = 0; mma_idx < num_mmas; ++ mma_idx) {
                    const uint32_t score_stage_idx = kv_split_idx % kNumScoreStages;
                    const uint32_t issued_m = min(kNumQueriesPerMMA, task.num_q_block_queries - mma_idx * kNumQueriesPerMMA) * kHeadPitch;
                    const auto l0c_tile = l0c[l0c_stage_idx].as_mad_aligned(issued_m, issued_n);
                    mad(l0c_tile, l0a[mma_idx], l0b_tile, issued_m, issued_n, kHeadDim,
                        asc_unit_flag_mode::ENABLE_UPDATE, true);
                    wait_intra_block(PIPE_FIX, mma_idx, score_stage_idx);
                    copy_l0c_to_ub(ub_score[score_stage_idx].as_mad_aligned(kMMAHeads, issued_n), l0c_tile,
                                   issued_m, issued_n, asc_dual_dst_mode::DUAL_DST_DISABLE, mma_idx,
                                   infer_quant_mode<bfloat16_t, float>(), true, false,
                                   asc_unit_flag_mode::ENABLE_UPDATE);
                    set_intra_block(PIPE_FIX, mma_idx, score_stage_idx);
                    l0c_stage_idx = (l0c_stage_idx + 1) % kNumL0CStages;
                }
                asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(0));
                kv_stage_idx = (kv_stage_idx + 1) % kNumKVStages;
            }
            asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(1));
            for (uint32_t mma_idx = 0; mma_idx < num_mmas; ++ mma_idx)
                asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(mma_idx));
        }
        // Each AIV primes every score stage, even for an empty range or a partial QBlock.
        wait_flags<PIPE_M, PIPE_MTE1, 2>();
        wait_flags<PIPE_MTE1, PIPE_MTE2, kNumMMAsPerQBlock>();
        wait_intra_blocks<PIPE_FIX, kNumScoreStages>(0);
        wait_intra_blocks<PIPE_FIX, kNumScoreStages>(1);
    } else {
        const uint32_t aiv_idx = subblock_id;
        set_intra_blocks<PIPE_V, kNumScoreStages>(aiv_idx);
        set_flags<PIPE_MTE3, PIPE_V, kNumLogitsStages>();
        set_flags<PIPE_V, PIPE_MTE2, kNumWeightStages>();
        for (uint32_t stage_idx = 0; stage_idx < kNumGatherStages; ++ stage_idx)
            asc_sync_notify(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(kGatherEventBase + stage_idx));
        asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(kNumLogitsStages));
        asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(kNumLogitsStages));
        uint32_t logits_stage_idx = 0;
        uint32_t gather_stage_idx = 0;
        bool kv_prefetched = false;
        bool kv_converted = false;
        while (scheduler.next(task)) {
            const uint32_t num_kv_splits = task.kv_split_end - task.kv_split_begin;
            const uint32_t num_merged_kv_blocks = q_block_headers[task.query_begin].num_merged_kv_blocks;
            const auto q_block_physical_kv_token_starts = physical_kv_token_starts + static_cast<uint64_t>(task.query_begin) * num_max_sparse_blocks;
            const auto q_block_kv_splits = kv_split_outputs + static_cast<uint64_t>(task.query_begin) * ceil_div(num_max_sparse_blocks, kBlocksPerSplitKV);
            const uint32_t q_token_offset = aiv_idx * kNumQueriesPerMMA;
            const uint32_t q_token_idx = task.query_begin + q_token_offset;
            const uint32_t num_owned_queries = task.num_q_block_queries > q_token_offset ?
                min(kNumQueriesPerMMA, task.num_q_block_queries - q_token_offset) : 0;
            // Warm the second KV split guard before the first gather.
            const uint32_t second_kv_split_idx = task.kv_split_begin + 1;
            if (num_kv_splits >= 2 && get_num_kv_split_blocks<kSparseBlockKV>(num_merged_kv_blocks, second_kv_split_idx) == kBlocksPerSplitKV)
                asc_datacache_preload(reinterpret_cast<__gm__ uint64_t*>(
                    q_block_physical_kv_token_starts + (task.kv_split_begin + 2) * kBlocksPerSplitKV - 1), 0);
            for (uint32_t q_idx = 0; q_idx < num_owned_queries; ++ q_idx) {
                asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(q_idx));
                copy_gm_to_ub(ub_weights[q_idx].ptr(), weights.index(q_token_idx + q_idx, 0).ptr(),
                              1, kNumHeads, weights.stride_outer * sizeof(bfloat16_t),
                              asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
                asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(q_idx));
                asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(q_idx));
            }
            const uint32_t gather_sub_idx = aiv_idx ^ ((task.query_begin / kBlockQ) & 1u);
            const auto prefetch_kv = [&](__gm__ uint32_t* physical_kv_token_starts, uint32_t num_kv_blocks,
                                         uint32_t gather_sub_idx) __aicore__ {
                const event_t gather_event = static_cast<event_t>(kGatherEventBase + gather_stage_idx);
                const event_t nd_event = static_cast<event_t>(kGatherNDEventBase + gather_stage_idx);
                const auto data_nd = ub_gather_nd[gather_stage_idx];
                const uint32_t kv_block_offset = gather_sub_idx * (kGatherRows / kSparseBlockKV);
                const uint32_t num_data_kv_blocks = num_kv_blocks > kv_block_offset ?
                    min(kGatherRows / kSparseBlockKV, num_kv_blocks - kv_block_offset) : 0;
                asc_sync_wait(PIPE_MTE3, PIPE_MTE2, gather_event);
                // Padding columns are masked, and output counts exclude partial-block tails.
                sparse_mqa_logits_gather_kv_aiv<kSparseBlockKV, kIsFP4>(
                    physical_kv_token_starts, data_nd,
                    reinterpret_cast<__ubuf__ uint8_t*>(data_nd.addr + kGatherRows * kDataBytes),
                    kv, kv_sf, kv_block_offset, num_data_kv_blocks, num_kv_tokens);
                asc_sync_notify(PIPE_MTE2, PIPE_V, nd_event);
            };
            if (num_kv_splits && !kv_prefetched)
                prefetch_kv(q_block_physical_kv_token_starts + task.kv_split_begin * kBlocksPerSplitKV,
                            get_num_kv_split_blocks<kSparseBlockKV>(num_merged_kv_blocks, task.kv_split_begin), gather_sub_idx);
            kv_prefetched = false;
            for (uint32_t iter = 0; iter < num_kv_splits + kNumScoreStages; ++ iter) {
                if (iter < num_kv_splits) {
                    // Warm output metadata before KV convert and compute.
                    auto kv_split = q_block_kv_splits + task.kv_split_begin + iter;
                    asc_datacache_preload(reinterpret_cast<__gm__ uint64_t*>(kv_split), 0);
                    asc_datacache_preload(reinterpret_cast<__gm__ uint64_t*>(&kv_split->masks[kBlockQ - 1]), 0);
                    // Allow an extra KV split for FP4 block-index prefetch.
                    constexpr uint32_t kBlockPrefetchDistance = kIsFP4 ? 2 : 1;
                    if (iter + kBlockPrefetchDistance < num_kv_splits) {
                        auto blocks = q_block_physical_kv_token_starts + (task.kv_split_begin + iter + kBlockPrefetchDistance) * kBlocksPerSplitKV;
                        const uint32_t num_blocks = get_num_kv_split_blocks<kSparseBlockKV>(num_merged_kv_blocks, task.kv_split_begin + iter + kBlockPrefetchDistance);
                        for (uint32_t block_idx = gather_sub_idx * (kGatherRows / kSparseBlockKV); block_idx < min(num_blocks, (gather_sub_idx + 1) * (kGatherRows / kSparseBlockKV)); block_idx += 64 / sizeof(uint32_t))
                            asc_datacache_preload(reinterpret_cast<__gm__ uint64_t*>(blocks + block_idx), 0);
                    }
                    // Warm the full KV split tail guard.
                    const uint32_t prefetch_kv_split_idx = task.kv_split_begin + iter + 2;
                    if (iter + 2 < num_kv_splits && get_num_kv_split_blocks<kSparseBlockKV>(num_merged_kv_blocks, prefetch_kv_split_idx) == kBlocksPerSplitKV)
                        asc_datacache_preload(reinterpret_cast<__gm__ uint64_t*>(
                            q_block_physical_kv_token_starts + (task.kv_split_begin + iter + 3) * kBlocksPerSplitKV - 1), 0);
                    const event_t gather_event = static_cast<event_t>(kGatherEventBase + gather_stage_idx);
                    const event_t nd_event = static_cast<event_t>(kGatherNDEventBase + gather_stage_idx);
                    const auto data_nd = ub_gather_nd[gather_stage_idx];
                    const ub_ptr<int16_t> sf_nd(kGatherRows, kSFPairs,
                                                data_nd.addr + kGatherRows * kDataBytes);
                    if (!kv_converted) {
                        asc_sync_wait(PIPE_MTE2, PIPE_V, nd_event);
                        vf_sparse_mqa_logits_convert_kv<kGatherRows + 1, kIsFP4>(
                            data_nd.template ptr<uint32_t>(), ub_kv_nz[gather_stage_idx].template ptr<uint32_t>(),
                            sf_nd.template ptr<uint16_t>(), sf_nd.template ptr<uint16_t>(), kGatherRows);
                    }
                    kv_converted = false;
                    asc_sync_notify(PIPE_V, PIPE_MTE3, gather_event);
                    asc_sync_wait(PIPE_V, PIPE_MTE3, gather_event);
                    wait_intra_block(PIPE_MTE3, aiv_idx, 4);
                    copy_ubuf_to_cbuf(
                        l1kv[kv_stage_idx].offset_bytes(gather_sub_idx * kGatherRows * 32).ptr(),
                        ub_kv_nz[gather_stage_idx].ptr(), false, kDataBytes / 32, kGatherRows, 1, kGatherRows);
                    copy_ubuf_to_cbuf(
                        l1_sf_kv[kv_stage_idx].offset_bytes(gather_sub_idx * kGatherRows * 4).ptr(),
                        sf_nd.ptr(), false, 1, kGatherRows * 4 / 32, 0, 0);
                    asc_sync_notify(PIPE_MTE3, PIPE_MTE2, gather_event);
                    set_intra_block(PIPE_MTE3, aiv_idx, 3);
                    kv_stage_idx = (kv_stage_idx + 1) % kNumKVStages;
                    gather_stage_idx = (gather_stage_idx + 1) % kNumGatherStages;
                    SparseMQALogitsTask next_task;
                    if (iter + 1 < num_kv_splits) {
                        prefetch_kv(q_block_physical_kv_token_starts + (task.kv_split_begin + iter + 1) * kBlocksPerSplitKV,
                                    get_num_kv_split_blocks<kSparseBlockKV>(num_merged_kv_blocks, task.kv_split_begin + iter + 1), gather_sub_idx);
                    } else if (scheduler.peek(next_task)) {
                        const uint64_t next_query_idx = next_task.query_begin;
                        const uint32_t num_next_blocks = q_block_headers[next_query_idx].num_merged_kv_blocks;
                        if (num_next_blocks) {
                            prefetch_kv(physical_kv_token_starts + next_query_idx * num_max_sparse_blocks,
                                        get_num_kv_split_blocks<kSparseBlockKV>(num_next_blocks, 0),
                                        aiv_idx ^ ((next_query_idx / kBlockQ) & 1u));
                            kv_prefetched = true;
                        }
                    }
                }
                if (iter < kNumScoreStages)
                    continue;
                const uint32_t kv_split_idx = iter - kNumScoreStages;
                const uint32_t issued_n = aligned(
                    get_num_kv_split_blocks<kSparseBlockKV>(num_merged_kv_blocks, task.kv_split_begin + kv_split_idx) * kSparseBlockKV, kNumVecElems);
                auto kv_split = q_block_kv_splits + task.kv_split_begin + kv_split_idx;
                const uint32_t score_stage_idx = kv_split_idx % kNumScoreStages;
                if (!num_owned_queries)
                    continue;
                const uint32_t output0 = kv_split->output_ranges[q_token_offset];
                const uint32_t output1 = num_owned_queries == 2 ? kv_split->output_ranges[q_token_offset + 1] : 0;
                const bool has_output = (output0 | output1) >> 16;
                wait_intra_block(PIPE_V, aiv_idx, score_stage_idx);
                if (has_output) {
                    asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(logits_stage_idx));
                    // Fusion needs a second gather stage to overlap convert with reduction.
                    if (kNumGatherStages > 1 && (iter + 1 < num_kv_splits || (kv_prefetched && !kv_converted))) {
                        asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(kGatherNDEventBase + gather_stage_idx));
                        sparse_mqa_logits_reduce_select<kSparseBlockKV, kNumHeads, kIsFP4, true>(
                            ub_score[score_stage_idx].ptr(), ub_weights.ptr(), ub_selected_logits[logits_stage_idx].ptr(),
                            issued_n, num_owned_queries, kv_split->masks[q_token_offset].lo, kv_split->masks[q_token_offset].hi,
                            num_owned_queries == 2 ? kv_split->masks[q_token_offset + 1].lo : 0,
                            num_owned_queries == 2 ? kv_split->masks[q_token_offset + 1].hi : 0,
                            ub_gather_nd[gather_stage_idx].template ptr<uint32_t>(),
                            ub_kv_nz[gather_stage_idx].template ptr<uint32_t>(),
                            reinterpret_cast<__ubuf__ uint16_t*>(ub_gather_nd[gather_stage_idx].addr +
                                                                 kGatherRows * kDataBytes));
                        kv_converted = true;
                    } else {
                        sparse_mqa_logits_reduce_select<kSparseBlockKV, kNumHeads, kIsFP4>(
                            ub_score[score_stage_idx].ptr(), ub_weights.ptr(), ub_selected_logits[logits_stage_idx].ptr(),
                            issued_n, num_owned_queries, kv_split->masks[q_token_offset].lo, kv_split->masks[q_token_offset].hi,
                            num_owned_queries == 2 ? kv_split->masks[q_token_offset + 1].lo : 0,
                            num_owned_queries == 2 ? kv_split->masks[q_token_offset + 1].hi : 0);
                    }
                }
                set_intra_block(PIPE_V, aiv_idx, score_stage_idx);
                if (has_output) {
                    asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(logits_stage_idx));
                    asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(logits_stage_idx));
                    for (uint32_t q_idx = 0; q_idx < num_owned_queries; ++ q_idx) {
                        const uint32_t output_desc = q_idx ? output1 : output0;
                        const uint32_t num_output_tokens = output_desc >> 16;
                        if (num_output_tokens) {
                            copy_ub_to_gm(logits.index(q_token_idx + q_idx, output_desc & 0xffffu).ptr(),
                                          ub_selected_logits[logits_stage_idx].ptr() + q_idx * kSplitKV, 1, num_output_tokens,
                                          num_output_tokens * sizeof(bfloat16_t), asc_store_l2_cache_mode::NOTALLOC_CLEAN);
                        }
                    }
                    asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(logits_stage_idx));
                    logits_stage_idx = (logits_stage_idx + 1) % kNumLogitsStages;
                }
            }
            for (uint32_t q_idx = 0; q_idx < num_owned_queries; ++ q_idx)
                asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(q_idx));
        }
        // Return the persistent AIV with no outstanding local or cross-core credits.
        wait_flags<PIPE_MTE3, PIPE_V, kNumLogitsStages>();
        wait_flags<PIPE_V, PIPE_MTE2, kNumWeightStages>();
        wait_flags<PIPE_MTE3, PIPE_MTE2, kNumGatherStages, kGatherEventBase>();
        for (uint32_t stage_idx = 0; stage_idx < kNumKVStages; ++ stage_idx)
            wait_intra_block(PIPE_MTE3, aiv_idx, 4);
    }
}

} // namespace deep_gemm

namespace deep_gemm {
using namespace __cce_simd;
using namespace layout::paged_sparse_mqa_logits;

// Fetch both regions of each KV block from the same physical address pair.
template <uint32_t kSplitKV, uint64_t kPageStride, uint32_t kPageKV, bool kIsFP4, uint32_t kSparseBlockKV>
__aicore__ inline void paged_sparse_mqa_prefetch_kv(
    __gm__ uint8_t* raw_kv, __gm__ uint32_t* physical_kv_token_starts, uint32_t page, uint32_t num_rows,
    __ubuf__ uint8_t* scratch, uint32_t chunk_begin, uint32_t chunk_end
) {
    constexpr uint32_t kDataBytes = kHeadDim / (kIsFP4 ? 2 : 1);
    static_assert(kIsFP4 && kSparseSFBytes == 4 && kPageStride == kPageKV * 68);
    constexpr uint32_t kRows = kSplitKV / 2, kTokenBytes = kDataBytes + kSparseSFBytes, kRawBytes = kRows * kTokenBytes;
    constexpr uint32_t kStageBytes = 2 * kRawBytes;  // RAW DATA/SF + converted copy
    const uint32_t num_chunks = ceil_div(num_rows, kRows);
    for (uint32_t block_idx = 0; chunk_begin == 0 && block_idx < num_rows / kSparseBlockKV; block_idx += kDCacheLineBytes / sizeof(uint32_t))
        asc_datacache_preload(reinterpret_cast<__gm__ uint64_t*>(physical_kv_token_starts + page * (kCompactPageTokens / kSparseBlockKV) + block_idx), 0);
    for (uint32_t chunk_idx = chunk_begin; chunk_idx < num_chunks && chunk_idx < chunk_end; ++ chunk_idx) {
        const auto event = static_cast<event_t>(chunk_idx);
        auto raw = scratch + chunk_idx * kStageBytes;
        const uint32_t rows = min(kRows, num_rows - chunk_idx * kRows);
        asc_sync_wait(PIPE_V, PIPE_MTE2, event);
        for (uint32_t block_idx = 0; block_idx < rows / kSparseBlockKV; block_idx += 2) {
            const uint32_t offset = page * (kCompactPageTokens / kSparseBlockKV) + chunk_idx * (kRows / kSparseBlockKV) + block_idx;
            const uint32_t first = physical_kv_token_starts[offset], second = physical_kv_token_starts[offset + 1];
            if (first == 0xffffffffu)
                continue;  // Prepare sorts invalid blocks last.
            const auto lo = indexer_metadata::index_row(first, kPageKV);
            const bool paired = second != 0xffffffffu;
            const auto hi = indexer_metadata::index_row(paired ? second : first, kPageKV);
            // Metadata sorts each pair by physical address. Consecutive blocks
            // in one page form a single burst in both regions.
            const bool adjacent = paired && second == first + kSparseBlockKV && first / kPageKV == second / kPageKV;
            const uint32_t bursts = paired && !adjacent ? 2 : 1;
            const uint32_t tokens = adjacent ? 2 * kSparseBlockKV : kSparseBlockKV;
            const uint32_t row = block_idx * kSparseBlockKV;
            // Gathered payload is consumed once; keep the much smaller scale region cacheable.
            copy_gm_to_ub(raw + row * kDataBytes, raw_kv + lo.payload,
                          bursts, tokens * kDataBytes, hi.payload - lo.payload, asc_load_l2_cache_mode::NOTALLOC_KEEP);
            copy_gm_to_ub(raw + kRows * kDataBytes + row * kSparseSFBytes, raw_kv + lo.scale,
                          bursts, tokens * kSparseSFBytes, hi.scale - lo.scale, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
        }
        asc_sync_notify(PIPE_MTE2, PIPE_V, event);
    }
}

// Convert KV and publish it to compact storage and L1.
template <uint32_t kSplitKV, bool kIsFP4>
__aicore__ inline void paged_sparse_mqa_publish_kv(
    __gm__ uint8_t* compact, uint32_t page, uint32_t num_rows, __ubuf__ uint8_t* scratch,
    __cbuf__ uint8_t* l1_data, __cbuf__ uint8_t* l1_sf
) {
    constexpr uint32_t kDataBytes = kHeadDim / (kIsFP4 ? 2 : 1);
    constexpr uint32_t kRows = kSplitKV / 2, kTokenBytes = kDataBytes + kSparseSFBytes, kRawBytes = kRows * kTokenBytes;
    constexpr uint32_t kStageBytes = 2 * kRawBytes;
    const uint32_t num_chunks = ceil_div(num_rows, kRows);
    for (uint32_t chunk_idx = 0; chunk_idx < num_chunks; ++ chunk_idx) {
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
        // Pack each supply in its final L1 layout, without increasing its page allocation.
        auto output = compact + static_cast<uint64_t>(page) * (kCompactPageTokens * kTokenBytes);
        asc_copy_ub2gm_align(output + num_rows * kDataBytes + begin * kSparseSFBytes, scales, 1,
                             rows * kSparseSFBytes, asc_store_l2_cache_mode::NOTALLOC_CLEAN,
                             rows * kSparseSFBytes, rows * kSparseSFBytes);
        asc_copy_ub2gm_align(output + begin * 32, data, kDataBytes / 32, rows * 32,
                             asc_store_l2_cache_mode::NOTALLOC_CLEAN, num_rows * 32, kRows * 32);
        for (uint32_t frag_idx = 0; frag_idx < kDataBytes / 32; ++ frag_idx)
            asc_copy_ub2l1(l1_data + (frag_idx * kSplitKV + begin) * 32,
                           data + frag_idx * kRows * 32, aligned(rows, 128u) * 32);
        asc_copy_ub2l1(l1_sf + begin * kSparseSFBytes, scales, aligned(rows, 128u) * kSparseSFBytes);
        asc_sync_notify(PIPE_MTE3, PIPE_V, event);
    }
}

template <bool kFirst, bool kIsFP4, uint32_t kNumHeads, uint32_t kSparseBlockKV, uint64_t kPageStride, uint32_t kPageKV>
__aicore__ inline void paged_sparse_mqa_logits_impl(
    uint32_t weights_stride, uint32_t logits_stride,
    __gm__ uint8_t* q, __gm__ int16_t* sf_q, __gm__ uint8_t* raw_kv,
    __gm__ uint8_t* compact, __gm__ bfloat16_t* weights, __gm__ bfloat16_t* logits,
    __gm__ uint32_t* physical_kv_token_starts, __gm__ uint16_t* mapping, __gm__ uint32_t* kv_splits,
    uint32_t core_id, uint32_t num_cores, uint32_t subblock_id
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
    constexpr ub_ptr<bfloat16_t> ub_weights(1, aligned(2 * kNumHeads, 16u), ub_score.offset(kNumScoreStages));
    constexpr ub_ptr<bfloat16_t> ub_q_block_logits(1, 2 * kMaxOutputTokens, ub_weights.offset(1));
    constexpr ub_ptr<uint16_t> ub_mapping(1, 2 * kMaxOutputTokens / kSparseBlockKV + 128, ub_q_block_logits.offset(1));
    constexpr ub_ptr<bfloat16_t> next_weights(1, aligned(2 * kNumHeads, 16u), ub_mapping.offset(1));
    constexpr ub_ptr<uint16_t> next_ub_mapping(1, 2 * kMaxOutputTokens / kSparseBlockKV + 128, next_weights.offset(1));
    static_assert(next_ub_mapping.offset(1) <= kSparseUBBytes);
    // Two kSplitKV/2-row chunks, each holding RAW DATA/SF and its converted copy.
    constexpr ub_ptr<uint8_t> ub_first_scratch(1, 2 * kSplitKV * kTokenBytes,
                                               kFirst ? next_ub_mapping.offset(1) : ub_mapping.offset(1));
    static_assert(!kFirst || ub_first_scratch.offset(1) <= kSparseUBBytes);
    static_assert(l1_sf_kv.offset(kNumKVStages) <= L1SizeBytes);
    static_assert(single.offset(4) <= L0ASizeBytes && l0c.offset(2) <= L0CSizeBytes);
    asc_init();
    dcci(reinterpret_cast<__gm__ void*>(kv_splits), cache_line_t::ENTIRE_DATA_CACHE);
    const auto ranges = reinterpret_cast<__gm__ SplitKVRange*>(kv_splits);
    const uint32_t first_begin = ranges[2 * core_id].begin, second_begin = ranges[2 * core_id + 1].begin;
    const uint32_t num_first_kv_splits = ranges[2 * core_id].end - first_begin;
    const uint64_t num_kv_splits = num_first_kv_splits + static_cast<uint64_t>(ranges[2 * core_id + 1].end - second_begin);
    const auto kv_split_records = reinterpret_cast<__gm__ SplitKV*>(ranges + 2 * num_cores);
    const auto get_kv_split = [&](uint64_t kv_split_idx) __aicore__ {
        return kv_split_records + (kv_split_idx < num_first_kv_splits ? first_begin + kv_split_idx : second_begin + kv_split_idx - num_first_kv_splits);
    };
    if ASCEND_IS_AIC {
        asc_set_mmad_direction_n();
        set_flags<PIPE_M, PIPE_MTE1, kNumL0BStages>();
        if constexpr (!kFirst)
            set_flags<PIPE_MTE1, PIPE_MTE2, kNumKVStages, 2>();
        if constexpr (kFirst)
            for (uint32_t stage = 0; stage < kNumKVStages; ++ stage)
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
                for (uint32_t query = 0; query < num_q_block_queries; ++ query) {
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
        for (uint64_t kv_split_idx = 0; kv_split_idx < num_kv_splits; ++ kv_split_idx) {
            const auto kv_split = get_kv_split(kv_split_idx);
            for (uint32_t pair_idx = 0; pair_idx < 2; ++ pair_idx) {
                const uint32_t query_mask = SplitKV::query_mask(kv_split->control, pair_idx);
                if (!query_mask)
                    continue;
                const bool load_kv = pair_idx == 0 || !SplitKV::query_mask(kv_split->control, 0);
                const bool release_kv = pair_idx == 1 || !SplitKV::query_mask(kv_split->control, 1);
                const uint32_t issued_n = (SplitKV::num_blocks(kv_split->control) * kSparseBlockKV + 127) / 128 * 128;
                if (load_kv && (kv_split->control & SplitKV::kQBlockBegin)) {
                    // Return Q storage only after all preceding matrix reads finish.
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
                    for (uint32_t idx = 0; idx < (num_q_block_queries + 1) / 2; ++ idx) {
                        if (idx * 2 + 1 < num_q_block_queries) {
                            copy_l1_to_l0a(pair[idx], current_q, idx * 2 * kHeadPitch, 0);
                            copy_l1_to_l0a_mx(pair[idx], current_sf, idx * 2 * kHeadPitch, 0, kHeadDim);
                        }
                        for (uint32_t q_idx = 0; q_idx < min(2u, num_q_block_queries - idx * 2); ++ q_idx) {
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
                        // Only load stored rows; masked MAD tail rows need no KV values.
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
        // Retire every initial buffer credit before the dispatcher reuses these event IDs.
        if constexpr (!kFirst) {
            wait_flags<PIPE_MTE1, PIPE_MTE2, 2>();
            wait_flags<PIPE_MTE1, PIPE_MTE2, kNumKVStages, 2>();
        }
        wait_flags<PIPE_M, PIPE_MTE1, kNumL0BStages>();
        wait_intra_blocks<PIPE_FIX, kNumScoreStages>(0);
        wait_intra_blocks<PIPE_FIX, kNumScoreStages>(1);
        set_intra_block(PIPE_FIX, 0, kFinishFlag);
        set_intra_block(PIPE_FIX, 1, kFinishFlag);
    } else {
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
                paged_sparse_mqa_prefetch_kv<kSplitKV, kPageStride, kPageKV, kIsFP4, kSparseBlockKV>(
                    raw_kv, physical_kv_token_starts,
                    record->compact_page_idx, aligned(SplitKV::num_blocks(record->control) * kSparseBlockKV, kCompactPageTokens), ub_first_scratch.ptr(), chunk_begin, chunk_end);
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
                paged_sparse_mqa_publish_kv<kSplitKV, kIsFP4>(
                    compact, record->compact_page_idx, n,
                    ub_first_scratch.ptr(), reinterpret_cast<__cbuf__ uint8_t*>(l1kv[stage].ptr()),
                    reinterpret_cast<__cbuf__ uint8_t*>(l1_sf_kv[stage].ptr()));
                set_intra_block(PIPE_MTE3, aiv_idx, kNumScoreStages + stage);
            }
        };
        if constexpr (kFirst) {
            set_flags<PIPE_V, PIPE_MTE2, 2>();
            set_flags<PIPE_MTE3, PIPE_V, 2>();
            for (uint32_t idx = 0; idx < kNumKVStages; ++ idx) {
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
        // V<->MTE2 events 0/1 serve RAW KV; 2/3 serve QBlock weights and mapping.
        set_flags<PIPE_V, PIPE_MTE2, 2, 2>();
        prefetch_q_block(0, 0);
        asc_sync_notify(PIPE_MTE3, PIPE_V, EVENT_ID2);
        uint32_t output_begins[2] = {};
        set_intra_blocks<PIPE_V, kNumScoreStages>(aiv_idx);
        for (uint64_t kv_split_idx = 0; kv_split_idx < num_kv_splits; ++ kv_split_idx) {
            const auto kv_split = get_kv_split(kv_split_idx);
            for (uint32_t pair_idx = 0; pair_idx < 2; ++ pair_idx) {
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
                        // Keep VF selection counts independent to avoid compiler-generated stack spills.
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
                    // Each core/QBlock intersection covers a contiguous interval in the original sparse list.
                    for (uint32_t local_query_idx = 0; local_query_idx < num_owned_queries; ++ local_query_idx) {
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
        }
        wait_intra_block(PIPE_MTE3, aiv_idx, kFinishFlag);
        if constexpr (kFirst) {
            // The last release leaves one KV EMPTY per stage, including stages with no work.
            for (uint32_t stage = 0; stage < kNumKVStages; ++ stage)
                if (aiv_idx == ((stage ^ 1u) & 1u))
                    wait_intra_block(PIPE_MTE3, aiv_idx, kNumScoreStages + stage);
        }
    }
}

} // namespace deep_gemm

namespace {
template <typename T>
__aicore__ inline __gm__ T* data(__gm__ int64_t* args, int slot) {
    auto tensor = reinterpret_cast<__gm__ Tensor*>(args[slot]);
    return reinterpret_cast<__gm__ T*>(tensor->buffer.addr) + tensor->start_offset;
}
}  // namespace

// All four externs start with Q, Q scales and KV. Decode passes a flat page
// buffer; prefill passes gathered rows. Sparse Q scales are four bytes per
// row, while dense Q scales are two planes of two-byte pairs.
extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
    using namespace deep_gemm;
    const auto* scales = reinterpret_cast<__gm__ Tensor*>(args[1]);
    const auto* keys = reinterpret_cast<__gm__ Tensor*>(args[2]);
    const bool paged = keys->ndims == 1;
    const bool sparse = scales->shapes[1] == 4;
    const uint32_t core_id = get_block_idx(args);
    uint32_t subblock_id = 0;
#if defined(__DAV_VEC__)
    subblock_id = get_sub_block_id(args);
#endif
    auto q_data = data<uint8_t>(args, 0);
    auto sf_q = reinterpret_cast<__gm__ int16_t*>(data<uint8_t>(args, 1));
    auto kv_data = data<uint8_t>(args, 2);
    const gm_ptr<uint8_t, Major::K> q(64, reinterpret_cast<uintptr_t>(q_data));
    const gm_ptr<uint8_t, Major::K> kv(64, reinterpret_cast<uintptr_t>(kv_data));
    const int weight_slot = paged ? 3 : 4;
    auto weight_data = data<bfloat16_t>(args, weight_slot);
    const int output_slot = paged ? 8 : (sparse ? 6 : 7);
    auto output = reinterpret_cast<__gm__ Tensor*>(args[output_slot]);
    auto logit_data = data<bfloat16_t>(args, output_slot);
    const gm_ptr<bfloat16_t, Major::K> weights(32, reinterpret_cast<uintptr_t>(weight_data));
    const gm_ptr<bfloat16_t, Major::K> logits(output->strides[0], reinterpret_cast<uintptr_t>(logit_data));

    if (!paged) {
        auto sf_kv = reinterpret_cast<__gm__ int16_t*>(data<uint8_t>(args, 3));
        if (sparse) {
            sparse_mqa_logits_impl<true, 32, 8>(
                q, kv, sf_kv, sf_q, weights, logits, data<uint32_t>(args, 5),
                static_cast<uint32_t>(args[7]), core_id, subblock_id);
        } else {
            mqa_logits_impl<true, 32, 128, 512, 64, 2, 2, 4, 32>(
                static_cast<uint32_t>(args[8]), static_cast<uint32_t>(args[9]), q, kv,
                sf_q, sf_kv, weights, logits, data<uint32_t>(args, 5), data<uint32_t>(args, 6),
                core_id, subblock_id);
        }
    } else if (sparse) {
        auto physical = data<uint32_t>(args, 4);
        auto mapping = data<uint16_t>(args, 5);
        auto kv_splits = data<uint32_t>(args, 6);
        auto compact = data<uint8_t>(args, 7);
        const uint32_t weights_stride = static_cast<uint32_t>(args[9]);
        const uint32_t logits_stride = static_cast<uint32_t>(args[10]);
        constexpr uint32_t num_cores = 32;
        if (args[11]) {
            paged_sparse_mqa_logits_impl<true, true, 32, 8, 8704, 128>(
                weights_stride, logits_stride, q_data, sf_q, kv_data, compact, weight_data, logit_data,
                physical, mapping, kv_splits, core_id, num_cores, subblock_id);
        } else {
            paged_sparse_mqa_logits_impl<false, true, 32, 8, 4352, 64>(
                weights_stride, logits_stride, q_data, sf_q, kv_data, compact, weight_data, logit_data,
                physical, mapping, kv_splits, core_id, num_cores, subblock_id);
        }
    } else {
        const bool produce_pool = reinterpret_cast<__gm__ Tensor*>(args[7])->ndims == 1;
        CandidateOutput candidates;
        if (produce_pool) {
            candidates.scores = data<bfloat16_t>(args, 9);
            candidates.counts = data<int32_t>(args, 10);
            candidates.stride = reinterpret_cast<__gm__ Tensor*>(args[9])->strides[0];
        }
        const auto scalars = args + (produce_pool ? 11 : 9);
        const uint32_t active = static_cast<uint32_t>(scalars[0]);
        const uint32_t table_stride = static_cast<uint32_t>(scalars[1]);
        const uint64_t page_stride = static_cast<uint64_t>(scalars[2]);
        if (scalars[3] == 64) {
            paged_mqa_logits_impl<true, 32, 128, 64, 512, 64, 2, 2, 4, false>(
                active, table_stride, page_stride, q, sf_q, kv, weights, logits,
                data<uint32_t>(args, 4), data<uint32_t>(args, 5), data<uint32_t>(args, 6), data<uint32_t>(args, 7),
                core_id, subblock_id, candidates);
        } else {
            paged_mqa_logits_impl<true, 32, 128, 128, 512, 64, 2, 2, 4, false>(
                active, table_stride, page_stride, q, sf_q, kv, weights, logits,
                data<uint32_t>(args, 4), data<uint32_t>(args, 5), data<uint32_t>(args, 6), data<uint32_t>(args, 7),
                core_id, subblock_id, candidates);
        }
    }
}
#endif

// DeepSelect BF16 TopK, including fused Decode restoration.
#if defined(INDEXER_SELECT)
// The persistent AICore loader copies the literal .text bytes and jumps to offset 0, so the
// entry point must be the first function the compiler emits. It is defined here, ahead of the
// algorithm body, and only dispatches to the tier runners defined at the bottom of the file.
namespace {
__aicore__ void run_tier_512(__gm__ int64_t* args);
__aicore__ void run_tier_1024(__gm__ int64_t* args);
__aicore__ void run_tier_4096(__gm__ int64_t* args);
}  // namespace

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
#if defined(__DAV_VEC__)
    // The regular third operand is a vector of offsets; Decode passes a 2-D pool.
    const bool decode = reinterpret_cast<__gm__ Tensor*>(args[2])->ndims == 2;
    const uint32_t topk = decode ? 512 : static_cast<uint32_t>(args[4]);
    if (topk <= 512)
        run_tier_512(args);
    else if (topk <= 1024)
        run_tier_1024(args);
    else
        run_tier_4096(args);
#endif
}


#include <bit>
#include <cstddef>
#include <cstdint>


#include <kernel_operator.h>

template <typename T1, typename T2>
__aicore__ constexpr auto ceil_div(T1 a, T2 b) -> decltype(a + b) {
    return (a + b - 1) / b;
}

template <typename T1, typename T2>
__aicore__ constexpr auto aligned(T1 a, T2 b) -> decltype(a + b) {
    return ceil_div(a, b) * b;
}

namespace topk_select_ascend {

inline constexpr uint32_t VEC_BYTES = 256;
inline constexpr uint32_t NUM_BF16_PER_VEC = VEC_BYTES / sizeof(uint16_t);  // 128 lanes
inline constexpr uint32_t NUM_U32_PER_VEC = VEC_BYTES / sizeof(uint32_t);   // 64 lanes
// The byte-histogram pass consumes two bf16 vectors (256 byte-lanes) per round.
inline constexpr uint32_t HIST_BYTES_PER_ROUND = 2 * NUM_BF16_PER_VEC;  // 256

// Upstream `structs.h` (Ascend branch) bound on the vocabulary per row.
inline constexpr uint32_t MAX_VOCAB_SIZE = 2 * 1024 * 1024;
inline constexpr uint32_t TOPK_UB_LIMIT_BYTES = 248 * 1024;
inline constexpr uint32_t VST_VLD_ALIGN_BYTES = 32;
inline constexpr uint32_t VST_VLD_ALIGN_ELEMENTS = VST_VLD_ALIGN_BYTES / sizeof(uint16_t);
// Padding after the candidate region: it lets the compacted filtered-count store
// round up to a whole vector and makes the rebuild scan's 128-lane over-read safe.
inline constexpr uint32_t TOPK_COMPACT_PADDING = 256;
inline constexpr uint32_t TOPK_HISTOGRAM_BINS = 256;

struct ShufflePage {
    uint32_t start_offset;
    uint32_t len;
};

// Map each logical scan page to a physical input range. Short inputs are scanned
// sequentially. For longer inputs, full pages are visited in a randomized order,
// while the physical tail is split at a 128-element boundary; the last tail segment
// is placed at the end of warmup and the preceding segment is visited last, keeping
// page starts aligned and avoiding out-of-bounds loads.
template <uint32_t NUM_WARMUP_PAGES, uint32_t SHUFFLE_PAGE_SIZE>
struct ShufflePermutationGenerator {
    uint32_t valid_len;
    uint32_t num_pages;
    uint32_t size;
    uint32_t seed0;
    uint32_t seed1;

    __aicore__ ShufflePermutationGenerator(uint32_t valid_len, uint64_t seed)
        : valid_len(valid_len),
          num_pages(ceil_div(valid_len, SHUFFLE_PAGE_SIZE)),
          size(num_pages > 1 ? num_pages - 2 : 0),
          seed0(static_cast<uint16_t>(seed)),
          seed1(static_cast<uint16_t>(seed >> 16) % (size == 0 ? 1 : size)) {}

    __aicore__ inline uint32_t reflect(uint32_t value, uint32_t pivot, uint32_t size) const {
        return value <= pivot ? pivot - value : size + pivot - value;
    }

    __aicore__ inline ShufflePage get_page_id(uint32_t logical_page_id) const {
        if (num_pages == 1)
            return {0, valid_len};

        if (num_pages <= NUM_WARMUP_PAGES) {
            const uint32_t start_offset = logical_page_id * SHUFFLE_PAGE_SIZE;
            const uint32_t len = start_offset + SHUFFLE_PAGE_SIZE <= valid_len
                                     ? SHUFFLE_PAGE_SIZE
                                     : valid_len - start_offset;
            return {start_offset, len};
        }

        const uint32_t last_start = aligned(valid_len - SHUFFLE_PAGE_SIZE, 128u);
        if (logical_page_id == NUM_WARMUP_PAGES - 1)
            return {last_start, valid_len - last_start};
        if (logical_page_id == num_pages - 1) {
            const uint32_t penultimate_start = (num_pages - 2) * SHUFFLE_PAGE_SIZE;
            return {penultimate_start, last_start - penultimate_start};
        }

        uint32_t value = logical_page_id < NUM_WARMUP_PAGES - 1 ? logical_page_id : logical_page_id - 1;

        value = (value * 65537u + seed0) % size;
        value = reflect(value, seed1, size);
        const uint32_t page_id = (value * 65521u + seed1) % size;
        return {page_id * SHUFFLE_PAGE_SIZE, SHUFFLE_PAGE_SIZE};
    }
};

// ---------------------------------------------------------------------------
// Algorithm parameters: one AlgoConfig per (tier, variant)
// ---------------------------------------------------------------------------
// Algorithm outline:
// 1. Split the row into pages of SHUFFLE_PAGE_SIZE elements and visit them in a
//    pseudo-random order (the permutation mixes rows with adversarial value
//    distributions so that the warmup threshold is unbiased).
// 2. The first WARMUP_PAGES visited pages are the warmup sample. Radix selection on
//    them gives the k-th largest value as `threshold`; afterwards only values
//    > threshold are kept, because smaller ones can never enter the current top-k.
// 3. Scan the remaining pages in blocks of BLOCK_SIZE elements, appending the values
//    > threshold to the candidate buffer. When the candidate count exceeds
//    MAX_TOPK + FILTERED_CAPACITY, merge them with the current top-k, run another
//    radix selection and update `threshold`. Repeat until the whole row is scanned.
//
// FILTERED_CAPACITY and WARMUP_PAGES were tuned per tier (and per variant). Hard
// constraints are the static_asserts in Kernel and the UB budget: the candidate
// region costs 3 * (MAX_TOPK + BLOCK_SIZE + FILTERED_CAPACITY + padding) * 2 B.
// Same parameters as upstream. Expressed as a type because the struct-type non-type
// template parameter form needs C++20 and the in-core CCE toolchain here is C++17.
template <uint32_t MAX_TOPK_, uint32_t FILTERED_CAPACITY_, uint32_t WARMUP_PAGES_,
          uint32_t NUM_STAGES_, uint32_t BLOCK_SIZE_, uint32_t SHUFFLE_PAGE_SIZE_>
struct AlgoConfig {
    static constexpr uint32_t MAX_TOPK = MAX_TOPK_;
    static constexpr uint32_t FILTERED_CAPACITY = FILTERED_CAPACITY_;
    static constexpr uint32_t WARMUP_PAGES = WARMUP_PAGES_;
    static constexpr uint32_t NUM_STAGES = NUM_STAGES_;
    static constexpr uint32_t BLOCK_SIZE = BLOCK_SIZE_;
    static constexpr uint32_t SHUFFLE_PAGE_SIZE = SHUFFLE_PAGE_SIZE_;
};

using ALGO_512_SHORT_SEQ = AlgoConfig<512, 4096, 2, 3, 16 * 1024, 2 * 1024>;
using ALGO_512_LONG_SEQ = AlgoConfig<512, 1536, 2, 3, 16 * 1024, 2 * 1024>;
using ALGO_1024_SHORT_SEQ = AlgoConfig<1024, 3072, 3, 3, 16 * 1024, 2 * 1024>;
using ALGO_1024_LONG_SEQ = AlgoConfig<1024, 2560, 3, 3, 16 * 1024, 2 * 1024>;
using ALGO_4096_SHORT_SEQ = AlgoConfig<4096, 2560, 4, 3, 16 * 1024, 2 * 1024>;
using ALGO_4096_LONG_SEQ = AlgoConfig<4096, 3072, 4, 3, 16 * 1024, 2 * 1024>;

// Rows no longer than SHORT_LONG_SEQ_SPLIT_POINT use the SHORT_SEQ variant, longer ones
// use LONG_SEQ. Both run the same algorithm; only the parameters differ, which is
// cheaper than paying for the fixed overhead of the long-row tuning on short rows.
inline constexpr uint32_t SHORT_LONG_SEQ_SPLIT_POINT_512 = 32832;
inline constexpr uint32_t SHORT_LONG_SEQ_SPLIT_POINT_1024 = 36800;
inline constexpr uint32_t SHORT_LONG_SEQ_SPLIT_POINT_4096 = 10432;

// Per-row runtime arguments of one kernel launch. Defined in kernel_body.h because
// its pointer members need the device-only `__gm__` qualifier.
struct RowArgs;

template <uint32_t MAX_TOPK_, bool SORTED_INDEX_, typename ALGO_CONFIG>
struct Kernel {
    // ================= 1. Compile-time knobs (from CONFIG) =================
    static constexpr uint32_t MAX_TOPK = MAX_TOPK_;
    static constexpr bool SORTED_INDEX = SORTED_INDEX_;
    static_assert(MAX_TOPK == 512 || MAX_TOPK == 1024 || MAX_TOPK == 4096,
                  "MAX_TOPK must be one of 512 / 1024 / 4096");
    static_assert(ALGO_CONFIG::MAX_TOPK == MAX_TOPK,
                  "the algorithm variant does not match CONFIG.MAX_TOPK");

    // ================= 2. Algorithm parameters (from ALGO_CONFIG) =================
    static constexpr uint32_t FILTERED_CAPACITY = ALGO_CONFIG::FILTERED_CAPACITY;
    static constexpr uint32_t NUM_WARMUP_PAGES = ALGO_CONFIG::WARMUP_PAGES;
    static constexpr uint32_t NUM_STAGES = ALGO_CONFIG::NUM_STAGES;
    static constexpr uint32_t BLOCK_SIZE = ALGO_CONFIG::BLOCK_SIZE;
    static constexpr uint32_t SHUFFLE_PAGE_SIZE = ALGO_CONFIG::SHUFFLE_PAGE_SIZE;
    static constexpr uint32_t SHUFFLE_PAGE_SIZE_BITS = __builtin_ctz(SHUFFLE_PAGE_SIZE);

    // ================= 3. Structural constraints =================
    static constexpr uint32_t PAGES_PER_BLOCK = BLOCK_SIZE / SHUFFLE_PAGE_SIZE;
    static constexpr uint32_t MAX_SHUFFLE_PAGES = ceil_div(MAX_VOCAB_SIZE, SHUFFLE_PAGE_SIZE);
    // Page-map ids: warmup takes [0, NUM_WARMUP_PAGES) and the block-aligned scan pages start at
    // PAGES_PER_BLOCK, so the last id is num_pages - NUM_WARMUP_PAGES + PAGES_PER_BLOCK - 1.
    // Rounded up to whole vectors to keep the metadata that follows 32B aligned.
    static constexpr uint32_t SHUFFLE_PAGE_CAPACITY =
        aligned(MAX_SHUFFLE_PAGES - NUM_WARMUP_PAGES + PAGES_PER_BLOCK, VST_VLD_ALIGN_ELEMENTS);
    static_assert((SHUFFLE_PAGE_CAPACITY * sizeof(uint16_t)) % VST_VLD_ALIGN_BYTES == 0,
                  "the page map must be vector sized to keep the following metadata aligned");
    static_assert(NUM_WARMUP_PAGES > 0 && NUM_STAGES > 0);
    static_assert(NUM_STAGES <= 8, "num_stages exceeds the available event IDs");
    static_assert(NUM_WARMUP_PAGES * SHUFFLE_PAGE_SIZE - 128 >= MAX_TOPK,
                  "warmup pages cannot hold top-k candidates");
    static_assert(BLOCK_SIZE % SHUFFLE_PAGE_SIZE == 0,
                  "block size must contain whole shuffle pages");
    static_assert((SHUFFLE_PAGE_SIZE & (SHUFFLE_PAGE_SIZE - 1)) == 0,
                  "shuffle page size must be a power of two");
    static_assert(SHUFFLE_PAGE_SIZE % NUM_BF16_PER_VEC == 0,
                  "streaming page lengths must be vector-sized (the scan loop has no tail mask)");
    static_assert((uint64_t(1) << 16) % BLOCK_SIZE == 0,
                  "BLOCK_SIZE must divide 64K so the virtual index high half is block-constant");
    static_assert(uint64_t(SHUFFLE_PAGE_CAPACITY) * SHUFFLE_PAGE_SIZE <= (uint64_t(1) << 32),
                  "shuffle page ids cannot reconstruct uint32 indices");
    static_assert(TOPK_COMPACT_PADDING >= VST_VLD_ALIGN_ELEMENTS,
                  "compact padding must cover filtered-count alignment");

    // ================= 4. Element / byte counts of each region =================
    static constexpr uint32_t WARMUP_ELEMENTS = NUM_WARMUP_PAGES * SHUFFLE_PAGE_SIZE;
    static constexpr uint32_t WARMUP_BYTES = WARMUP_ELEMENTS * sizeof(bfloat16_t);

    // Candidate region: k selected + at most one new block + filtered capacity,
    // plus the padding that lets the filtered-count store round up to a whole vector.
    static constexpr uint32_t CANDIDATE_CAPACITY = MAX_TOPK + BLOCK_SIZE + FILTERED_CAPACITY;
    static constexpr uint32_t CANDIDATE_ELEMENTS = CANDIDATE_CAPACITY + TOPK_COMPACT_PADDING;
    static constexpr uint32_t CANDIDATE_PART_BYTES = CANDIDATE_ELEMENTS * sizeof(uint16_t);
    static constexpr uint32_t CANDIDATE_BYTES = 3 * CANDIDATE_PART_BYTES;
    static_assert(CANDIDATE_PART_BYTES == aligned(CANDIDATE_PART_BYTES, VST_VLD_ALIGN_BYTES),
                  "candidate part must be 32B aligned");
    static_assert(WARMUP_BYTES <= CANDIDATE_BYTES,
                  "warmup sampling must alias the candidate value part");

    static constexpr uint32_t INPUT_BYTES = NUM_STAGES * BLOCK_SIZE * sizeof(bfloat16_t);
    static constexpr uint32_t HISTOGRAM_BYTES = TOPK_HISTOGRAM_BINS * sizeof(uint16_t);
    static constexpr uint32_t THRESHOLD_BYTES = VST_VLD_ALIGN_BYTES;
    static constexpr uint32_t THRESHOLD_ELEMENTS = THRESHOLD_BYTES / sizeof(uint16_t);
    static constexpr uint32_t STATE_BYTES = VST_VLD_ALIGN_BYTES + 64 * sizeof(uint32_t);
    static constexpr uint32_t TEMPORARY_POSITION_BYTES =
        aligned(MAX_TOPK * sizeof(uint16_t), VST_VLD_ALIGN_BYTES);
    static constexpr uint32_t TEMPORARY_POSITION_ELEMENTS =
        TEMPORARY_POSITION_BYTES / sizeof(uint16_t);
    static constexpr uint32_t SHUFFLE_PAGE_ID_BYTES = SHUFFLE_PAGE_CAPACITY * sizeof(uint16_t);

    // ================= 5. Metadata end / explicit pad / input staging start =================
    static constexpr uint32_t SHUFFLE_PAGE_ID_END =
        CANDIDATE_BYTES + 2 * HISTOGRAM_BYTES + THRESHOLD_BYTES + STATE_BYTES +
        TEMPORARY_POSITION_BYTES + SHUFFLE_PAGE_ID_BYTES;
    static constexpr uint32_t METADATA_END = SHUFFLE_PAGE_ID_END;
    // `gather_base = filter_source - (uint16_t)virtual_index_base` may subtract up to
    // 3 blocks (49152 elements), so the input staging has to stay above the u16 range.
    static constexpr uint32_t MIN_INPUT_OFFSET = (uint32_t(1) << 16) * sizeof(bfloat16_t);
    static constexpr uint32_t RESERVED_BYTES =
        MIN_INPUT_OFFSET > METADATA_END ? MIN_INPUT_OFFSET - METADATA_END : 0;
    static constexpr uint32_t INPUT_OFFSET = METADATA_END + RESERVED_BYTES;
    static constexpr uint32_t UB_END = INPUT_OFFSET + INPUT_BYTES;
    static_assert(INPUT_OFFSET >= MIN_INPUT_OFFSET,
                  "input staging must be reachable by the u16 gather offset");
    static_assert(INPUT_OFFSET >= METADATA_END, "input staging overlaps metadata");

    // ================= 6. Sort workspace (aliased onto the input staging) =================
    static constexpr uint32_t SORT_INDEX_BYTES = MAX_TOPK * sizeof(uint32_t);
    // Empirical AscendC::Sort temporary size: 512 + 11 * k (matches SortImpl).
    static constexpr uint32_t SORT_TEMPORARY_BYTES = 512 + 11 * MAX_TOPK;
    static constexpr uint32_t SORT_WORKSPACE_BYTES =
        3 * SORT_INDEX_BYTES + SORT_TEMPORARY_BYTES;

    // ================= 7. Unified-buffer memory plan =================
    // A lens over raw UB: the base address is modelled as 0, so a member's byte
    // offset *is* its UB address (`(Ub*)0` is used by the driver). Field declaration
    // order below == address order, and the plan must never contain a pointer (the
    // vector frontend would treat it as UB payload).
    //
    //   [ candidate value | index_low | index_high | metadata | reserved | overlay ]
    struct alignas(VST_VLD_ALIGN_BYTES) UnifiedBufferMemoryPlan {
        static_assert(sizeof(bfloat16_t) == sizeof(uint16_t),
                      "UB plan assumes a 2-byte value type (bf16 / u16)");

        // ---- nested types ----
        // State that must survive across radix rebuilds. `_pad0` puts
        // `nan_lane_count` at +32 so it can be read with one 32B-aligned load.
        struct State {
            uint32_t result_count;  // number of live candidates (read as result_count[0])
            uint8_t _pad0[VST_VLD_ALIGN_BYTES - sizeof(uint32_t)];
            uint32_t nan_lane_count;  // number of NaN values seen (only != 0 is tested)
            uint8_t _pad1[STATE_BYTES - VST_VLD_ALIGN_BYTES - sizeof(uint32_t)];
        };
        static_assert(sizeof(State) == STATE_BYTES, "state size must be frozen");

        // Input staging and the sort workspace are live in disjoint phases: every
        // GM->UB load has completed before the final index preparation / Sort runs.
        union Overlay {
            alignas(VST_VLD_ALIGN_BYTES) bfloat16_t input_staging[NUM_STAGES * BLOCK_SIZE];
            struct Sort {
                alignas(VST_VLD_ALIGN_BYTES) int32_t source_index[MAX_TOPK];
                alignas(VST_VLD_ALIGN_BYTES) int32_t sorted_index[MAX_TOPK];
                alignas(VST_VLD_ALIGN_BYTES) uint32_t permutation[MAX_TOPK];
                alignas(VST_VLD_ALIGN_BYTES) uint8_t temporary[SORT_TEMPORARY_BYTES];
            } sort;
            Overlay() {}
        };

        // ---- members: declaration order == UB address order ----
        // Candidate bf16 values. The warmup sampler uses [0, WARMUP_ELEMENTS) of this
        // same field; after the warmup selection [0, k) holds the current top-k values.
        bfloat16_t candidate_value[CANDIDATE_ELEMENTS];
        // Candidate virtual index, low 16 bits. The short-row path borrows the whole
        // field as an int32 output buffer (valid_len <= topk).
        uint16_t candidate_index_low[CANDIDATE_ELEMENTS];
        // Candidate virtual index, high 16 bits (constant within one block). The
        // sorted-index path borrows the whole field to hold the sorted values.
        uint16_t candidate_index_high[CANDIDATE_ELEMENTS];
        // Low-byte histogram scratch / AR counter scratch, rebuilt every round.
        uint16_t histogram[TOPK_HISTOGRAM_BINS];
        // High-byte histogram accumulated over every value ever scanned; survives rebuilds.
        uint16_t high_histogram[TOPK_HISTOGRAM_BINS];
        // Current threshold, raw bf16 bit pattern in lane 0 (broadcast when read).
        uint16_t threshold[THRESHOLD_ELEMENTS];
        // Result count / NaN count (see State).
        State state;
        // Positions of the selected candidates (u16 stream, length k).
        uint16_t temporary_position[TEMPORARY_POSITION_ELEMENTS];
        // Virtual page id -> physical page start (offset / 128); valid from warmup on.
        uint16_t shuffle_page_ids[SHUFFLE_PAGE_CAPACITY];
        // Explicit pad raising the metadata end to MIN_INPUT_OFFSET (0 / 1184 / 4256 / 14496 B).
        uint8_t reserved_to_min_input_offset[RESERVED_BYTES];
        // Streaming input staging <-> final Sort workspace (see Overlay).
        alignas(VST_VLD_ALIGN_BYTES) Overlay overlay;

        // ---- byte offsets needed by AscendC::Sort ----
        // Sort() takes byte offsets into UB instead of field references. Its workspace
        // overlays the input staging, so `source_index` already starts at INPUT_OFFSET;
        // only the members after it need an explicit offset here. Every array of
        // Overlay::Sort is 32B-aligned, so the natural struct layout matches these
        // prefix sums (asserted below).
        static_assert(SORT_INDEX_BYTES % VST_VLD_ALIGN_BYTES == 0,
                      "sort arrays must be 32B-aligned so these offsets match Overlay::Sort");
        static constexpr uintptr_t SORTED_INDEX_OFFSET = INPUT_OFFSET + SORT_INDEX_BYTES;
        static constexpr uintptr_t SORT_PERMUTATION_OFFSET =
            SORTED_INDEX_OFFSET + SORT_INDEX_BYTES;
        static constexpr uintptr_t SORT_TEMPORARY_OFFSET =
            SORT_PERMUTATION_OFFSET + SORT_INDEX_BYTES;
        static constexpr uintptr_t SORT_END = SORT_TEMPORARY_OFFSET + SORT_TEMPORARY_BYTES;
    };

    using Ub = UnifiedBufferMemoryPlan;

    // ================= 8. Capacity limits of the plan =================
    static_assert(sizeof(Ub) == UB_END, "UB plan layout does not match the byte-count plan");
    static_assert(alignof(Ub) == VST_VLD_ALIGN_BYTES, "UB plan must be 32B aligned");
    static_assert(UB_END <= TOPK_UB_LIMIT_BYTES, "topk_select UB layout overflow");
    static_assert(SORT_WORKSPACE_BYTES <= INPUT_BYTES,
                  "sorted-index workspace does not fit in the reused input staging");
    static_assert(!SORTED_INDEX || Ub::SORT_END <= TOPK_UB_LIMIT_BYTES,
                  "sorted-index workspace exceeds UB capacity");
    static_assert(!SORTED_INDEX || MAX_TOPK <= CANDIDATE_ELEMENTS,
                  "top-k candidates must fit in the candidate value part");
    static_assert(CANDIDATE_BYTES % VST_VLD_ALIGN_BYTES == 0,
                  "candidate region must be 32B aligned");
    static_assert(INPUT_OFFSET % VST_VLD_ALIGN_BYTES == 0,
                  "input staging must be 32B aligned");

    // ================= 9. Named event (flag) IDs of the vector-core driver =================
    // On dav-3510 an event ID is a 3-bit value (0..7) and the ID space is independent
    // per (src, dst) pipe pair, so every group below is a disjoint range on its own
    // pipe pair rather than a global slot.
    struct Flags {
        // V -> MTE2: the input stage buffer has been consumed and MTE2 may refill it.
        static constexpr uint32_t INPUT_STAGE_FREE_BASE = 0;  // [0, NUM_STAGES)
        // MTE2 -> V: stage data has landed. Warmup pages use a disjoint range on the
        // same pipe pair so that the two sources never share an ID.
        static constexpr uint32_t INPUT_STAGE_FULL_BASE = 0;  // [0, NUM_STAGES)
        static constexpr uint32_t WARMUP_PAGE_FULL_BASE = 4;  // [4, 4 + WARMUP_PAGES)
        // V -> MTE3 / MTE3 -> V: the output value/index block is ready / drained.
        static constexpr uint32_t OUTPUT_READY = 0;
        static constexpr uint32_t OUTPUT_DRAINED = 0;
        // S -> V: the scalar core finished writing the page map (`shuffle_page_ids`) and the vector-side index restoration may now read it.
        static constexpr uint32_t PAGE_MAP_READY = 0;
        // V -> S: the NaN lane counter (and the result count) are visible to the scalar core.
        static constexpr uint32_t NAN_LANE_COUNT_READY = 0;
    };
    static_assert(NUM_STAGES <= Flags::WARMUP_PAGE_FULL_BASE,
                  "too many stages: the free flag IDs overlap the warmup page IDs");
    static_assert(Flags::WARMUP_PAGE_FULL_BASE + NUM_WARMUP_PAGES <= 8,
                  "warmup page flag IDs out of range");
    static_assert(Flags::INPUT_STAGE_FREE_BASE + NUM_STAGES <= 8,
                  "input stage free flag IDs out of range");
    static_assert(Flags::INPUT_STAGE_FULL_BASE + NUM_STAGES <= 8,
                  "input stage full flag IDs out of range");

    // ================= 10. Device functions (defined in kernel_body.h) =================
    // Every device function takes the UB plan as its first argument and scalars after
    // it; the plan is the only piece of kernel state that is not a compile-time fact.
    template <bool IS_INITIALIZE>
    static __simd_callee__ void accumulate_nan_lane_count(__ubuf__ Ub& ub, __ubuf__ bfloat16_t* values, uint32_t count);

    static __simd_callee__ void restore_index(__ubuf__ Ub& ub, vector_uint16_t index_low, vector_uint16_t index_high, uint32_t offset, int32_t output_idx_offset, vector_bool mask);

    template <bool DO_RESTORE_INDEX>
    static __simd_vf__ void prepare_index_vf(__ubuf__ Ub& ub, uint32_t topk, uint32_t valid_count, int32_t output_idx_offset);

    static __simd_vf__ void fill_nan_sentinel_vf(__ubuf__ Ub& ub, __ubuf__ int32_t* destination, uint32_t count);

    template <bool IS_INITIALIZE>
    static __simd_vf__ void build_high_histogram_vf(__ubuf__ Ub& ub, __ubuf__ bfloat16_t* values, uint32_t count, uint32_t keep_count);

    static __simd_vf__ void get_sorted_value_vf(__ubuf__ Ub& ub, uint32_t topk);

    template <bool IS_WARMUP, bool GENERATE_INDEX = false, uint32_t GENERATED_INDEX_CAPACITY = 0, bool IS_FINALIZE = false>
    static __simd_vf__ void select_candidates_vf(__ubuf__ Ub& ub, uint32_t keep_count, uint32_t warmup_source_count, uint32_t filter_source_count, uint32_t filter_index_base, uint32_t filter_stage);

    template <bool RETURN_VALUE>
    static __simd_vf__ void prepare_short_row_vf(__ubuf__ Ub& ub, uint32_t valid_count, uint32_t topk, uint16_t value_fill_bits, int32_t index_fill);

    // ================= 11. Driver (defined in kernel_body.h) =================
    // The kernel entry point for one row. Defined out of class so that the free
    // per-row dispatch in kernel_body.h can pick the SHORT_SEQ/LONG_SEQ variant at runtime.
    static __aicore__ void run(const RowArgs& row);
};

}  // namespace topk_select_ascend



#include <cstdint>

#include <adv_api/sort/sort.h>
#include <c_api/asc_simd.h>
#include <kernel_operator.h>


using namespace AscendC;

namespace topk_select_ascend {

/*
Accumulate a 256-bin bf16 byte histogram into two 128-lane vectors.
For the low byte, only values whose raw high byte matches `prefix` are counted;
`prefix` should be a distorted number. `DESCENDING` controls the bucket order:
- IS_HIGH_BYTE && DESCENDING: hist[i] += #[high_byte(distort(number)) >= ~i]
- !IS_HIGH_BYTE && !DESCENDING: hist[i] += #[low_byte(distort(number)) <= i]
*/
template <bool IS_HIGH_BYTE, bool DESCENDING = false>
__simd_callee__ inline void accumulate_histogram(vector_uint16_t& hist_low,
                                                 vector_uint16_t& hist_high,
                                                 __ubuf__ bfloat16_t* values, uint32_t count,
                                                 vector_uint8_t prefix) {

    vector_bool mask_u8 = asc_create_mask_b8(PAT_ALL);
    vector_uint8_t positive_flip, negative_flip;
    asc_duplicate_scalar(positive_flip, uint8_t(DESCENDING ? 0x7f : 0x80), mask_u8);
    asc_duplicate_scalar(negative_flip, uint8_t(DESCENDING ? 0x00 : 0xff), mask_u8);
    vector_uint8_t raw_prefix;
    vector_bool negative_prefix;
    if constexpr (!IS_HIGH_BYTE) {
        static_assert(DESCENDING == false);
        asc_lt_scalar(negative_prefix, prefix, uint8_t(0x80), mask_u8);
        vector_uint8_t prefix_flip;
        asc_select(prefix_flip, negative_flip, positive_flip, negative_prefix);
        asc_xor(raw_prefix, prefix, prefix_flip, mask_u8);
    } else {
        static_assert(DESCENDING == true);
    }
    uint32_t remaining = count;
    const uint32_t rounds = ceil_div(count, HIST_BYTES_PER_ROUND);
    auto* source = reinterpret_cast<__ubuf__ uint16_t*>(values);
    #pragma unroll 1
    for (uint32_t round = 0; round < rounds; ++round) {
        vector_uint8_t low_byte, high_byte;
        asc_loadalign_deintlv_postupdate(
            low_byte, high_byte,
            reinterpret_cast<__ubuf__ uint8_t*&>(source),
            2*HIST_BYTES_PER_ROUND
        );

        vector_bool active = asc_update_mask_b8(remaining);
        if constexpr (IS_HIGH_BYTE) {
            // DESCENDING must be True
            vector_bool nonnegative;
            asc_ge_scalar(nonnegative, reinterpret_cast<vector_int8_t&>(high_byte), int8_t(0),
                        mask_u8);
            // No asc_* C-API exposes MODE_MERGING for vxor; keep the raw intrinsic.
            vxor(high_byte, high_byte, positive_flip, nonnegative, MODE_MERGING);
            asc_cumulative_histogram_bin0(hist_low, high_byte, active);
            asc_cumulative_histogram_bin1(hist_high, high_byte, active);
        } else {
            // DESCENDING must be False
            // No asc_* C-API exposes MODE_MERGING for vxor; keep the raw intrinsic.
            vxor(low_byte, low_byte, negative_flip, negative_prefix, MODE_MERGING);
            vector_bool selected;
            asc_eq(selected, high_byte, raw_prefix, active);
            asc_cumulative_histogram_bin0(hist_low, low_byte, selected);
            asc_cumulative_histogram_bin1(hist_high, low_byte, selected);
        }
    }
}

/*
Find the first bucket whose cumulative histogram count reaches `rank`, then broadcast its index
i.e. `bucket` is filled with the smallest i such that (hist_low .concat. hist_high)[i] >= rank.
`rank` should be a "unified" (all positions having the same value) vector register
*/
[[maybe_unused]]
__simd_callee__ inline void find_bucket(vector_uint16_t& bucket, vector_uint16_t hist_low,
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


// Given the descending high-byte histogram, find the exact BF16 pivot and the
// number of slots left for ties. Both the streaming and resident paths use it.
__simd_callee__ inline void radix_cutoff(
    vector_uint16_t hist_low, vector_uint16_t hist_high, __ubuf__ bfloat16_t* source_value,
    uint32_t source_count, uint32_t keep_count, vector_uint16_t& threshold_key,
    vector_uint16_t& equal_limit) {
    const vector_bool mask_u16 = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t rank, high_bucket;
    asc_duplicate_scalar(rank, static_cast<uint16_t>(keep_count), mask_u16);
    find_bucket(high_bucket, hist_low, hist_high, rank);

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
    // high_prefix = 0xff - high_bucket.  Note that `high_bucket` (the
    // descending rank key D_high) is rewritten in place into the ascending
    // key A_high = 0xff - D_high from here on.
    asc_duplicate_scalar(scratch, uint16_t(0xff), mask_u16);
    asc_sub(high_bucket, scratch, high_bucket, mask_u16);

    vector_uint8_t high_prefix, unused_high_byte;
    asc_deintlv(high_prefix, unused_high_byte, reinterpret_cast<vector_uint8_t&>(high_bucket),
            reinterpret_cast<vector_uint8_t&>(high_bucket));
    asc_xor(hist_low, hist_low, hist_low, mask_u16);    // clear hist_low and hist_high
    asc_xor(hist_high, hist_high, hist_high, mask_u16);
    accumulate_histogram<false>(hist_low, hist_high, source_value, source_count,
                                     high_prefix);

    vector_uint16_t low_bucket;
    vector_uint16_t high_bucket_count;
    // low_rank = hist_high[127] - rank + 1, where hist_high[127] is the
    // number of elements in the pivot high-byte bucket.
    // low_bucket = first b where the low-byte cumulative histogram >= low_rank
    asc_duplicate_highest(high_bucket_count, hist_high, mask_u16);
    asc_sub(rank, high_bucket_count, rank, mask_u16);
    asc_add(rank, rank, one, mask_u16);
    find_bucket(low_bucket, hist_low, hist_high, rank);
    vector_uint16_t pivot_low_count, greater_count;
    // greater_count = previous_count
    //               + (hist_high[127] - hist[low_bucket])   // strictly greater in the bucket
    // equal_limit = keep_count - greater_count
    asc_and(bucket_lane, low_bucket, lane_mask, mask_u16);
    asc_lt_scalar(bucket_condition, low_bucket, uint16_t(128), mask_u16);
    asc_select(scratch, hist_low, hist_high, bucket_condition);
    asc_gather(pivot_low_count, scratch, bucket_lane);

    asc_sub(rank, high_bucket_count, pivot_low_count, mask_u16);
    asc_add(greater_count, previous_count, rank, mask_u16);
    asc_duplicate_scalar(rank, static_cast<uint16_t>(keep_count), mask_u16);
    asc_sub(equal_limit, rank, greater_count, mask_u16);

    // threshold_key = (A_high << 8) | A_low, then un-distort the ascending
    // key back to the raw bf16 bit pattern: xor 0x8000 for a non-negative
    // threshold, 0xffff for a negative one.
    asc_shiftleft_scalar(threshold_key, high_bucket, int16_t(8), mask_u16);
    asc_or(threshold_key, threshold_key, low_bucket, mask_u16);
    asc_ge_scalar(bucket_condition, high_bucket, uint16_t(0x80), mask_u16);
    asc_duplicate_scalar(lane_mask, uint16_t(0x8000), mask_u16);
    asc_duplicate_scalar(scratch, uint16_t(0xffff), mask_u16);
    asc_select(scratch, lane_mask, scratch, bucket_condition);
    asc_xor(threshold_key, threshold_key, scratch, mask_u16);
}

// Per-row runtime arguments
// `TopkSelectArgs` is row-agnostic. The per-row pointers and scalars are derived once
// in `run_topk_select_row()` and passed down as one value instead of nine parameters.
struct RowArgs {
    __gm__ bfloat16_t* row_in;
    __gm__ bfloat16_t* row_out_value;
    __gm__ int32_t* row_out_index;
    int32_t output_idx_offset;  // already read from args.output_idx_offset; 0 if absent
    uint32_t valid_len;
    uint32_t topk;
    bool return_value;
    bool abort_when_nan_found;
    int32_t idx_oob_fill;
    uint16_t value_oob_fill_bits;
    __gm__ int32_t* pool;
    __gm__ int32_t* pages;
    uint32_t capacity, width, page_rows;
};


/*
Count the lanes that contain a NaN in [values, values + count) and accumulate them into
`ub.state.nan_lane_count`. `count` may be any element count: the last vector is
masked with the remaining lanes.
*/
template <uint32_t MAX_TOPK_, bool SORTED_INDEX_, typename ALGO_CONFIG>
template <bool IS_INITIALIZE>
__simd_callee__ inline void Kernel<MAX_TOPK_, SORTED_INDEX_, ALGO_CONFIG>::accumulate_nan_lane_count(
    __ubuf__ Ub& ub, __ubuf__ bfloat16_t* values, uint32_t count) {
    __ubuf__ uint32_t* nan_lane_count = &ub.state.nan_lane_count;
    vector_bool full_mask = asc_create_mask_b16(PAT_ALL);
    vector_bool acc_is_nan_mask = asc_create_mask_b16(PAT_ALLF);
    uint32_t remaining = count;
    auto* values_ptr = values;
    #pragma unroll 1
    for (uint32_t offset = 0; offset < count; offset += NUM_BF16_PER_VEC) {
        vector_bool active_mask = asc_update_mask_b16(remaining);
        vector_bfloat16_t value;
        asc_loadalign_postupdate(value, values_ptr, static_cast<int32_t>(NUM_BF16_PER_VEC));
        vector_bool is_nan_mask;
        asc_ne(is_nan_mask, value, value, active_mask);
        asc_or(acc_is_nan_mask, acc_is_nan_mask, is_nan_mask, full_mask);
    }
    vector_uint16_t nan_as_u16;
    asc_duplicate_scalar(nan_as_u16, uint16_t(1), acc_is_nan_mask);
    vector_uint32_t current_nan_lane_count;
    asc_reduce_sum(current_nan_lane_count, nan_as_u16, full_mask);
    if constexpr (!IS_INITIALIZE) {
        vector_uint32_t old_nan_lane_count;
        asc_loadalign(old_nan_lane_count, nan_lane_count);
        asc_add(current_nan_lane_count, current_nan_lane_count, old_nan_lane_count, full_mask);
    }
    asc_storealign_1st(nan_lane_count, current_nan_lane_count);
}

// Reconstruct the position within the input row from the split virtual index, then
// apply output_idx_offset to produce the final output index:
//   x = index_low | (index_high << 16)
//   input_row_index = shuffle_page_ids[x >> SHUFFLE_PAGE_SIZE_BITS] * 128
//                     + x % shuffle_page_size
//   output_index = input_row_index + output_idx_offset
template <uint32_t MAX_TOPK_, bool SORTED_INDEX_, typename ALGO_CONFIG>
__simd_callee__ inline void Kernel<MAX_TOPK_, SORTED_INDEX_, ALGO_CONFIG>::restore_index(__ubuf__ Ub& ub,
                                                                vector_uint16_t index_low,
                                                                vector_uint16_t index_high,
                                                                uint32_t offset,
                                                                int32_t output_idx_offset,
                                                                vector_bool mask) {
    constexpr int16_t PAGE_ID_HIGH_SHIFT = 16 - SHUFFLE_PAGE_SIZE_BITS;
    __ubuf__ uint16_t* shuffle_page_ids = ub.shuffle_page_ids;
    __ubuf__ int32_t* destination = reinterpret_cast<__ubuf__ int32_t*>(ub.overlay.input_staging);
    vector_uint16_t page_in_low, page_from_high, virtual_page_id, physical_page_id;
    asc_shiftright_scalar(page_in_low, index_low,
                          static_cast<int16_t>(SHUFFLE_PAGE_SIZE_BITS), mask);
    asc_shiftleft_scalar(page_from_high, index_high, PAGE_ID_HIGH_SHIFT, mask);
    asc_or(virtual_page_id, page_from_high, page_in_low, mask);
    asc_gather(physical_page_id, shuffle_page_ids, virtual_page_id, mask);
    asc_shiftleft_scalar(index_low, index_low, PAGE_ID_HIGH_SHIFT, mask);
    asc_shiftright_scalar(index_low, index_low, PAGE_ID_HIGH_SHIFT, mask);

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

template <uint32_t MAX_TOPK_, bool SORTED_INDEX_, typename ALGO_CONFIG>
template <bool DO_RESTORE_INDEX>
__simd_vf__ inline void Kernel<MAX_TOPK_, SORTED_INDEX_, ALGO_CONFIG>::prepare_index_vf(__ubuf__ Ub& ub, uint32_t topk,
                                                               uint32_t valid_count,
                                                               int32_t output_idx_offset) {
    __ubuf__ uint16_t* index_low = ub.candidate_index_low;
    __ubuf__ uint16_t* index_high = ub.candidate_index_high;
    // The short-row path leaves the offset-free prepared indices in the low-index field.
    __ubuf__ int32_t* prepared_index = reinterpret_cast<__ubuf__ int32_t*>(ub.candidate_index_low);
    // The input staging is idle by now, so the prepared indices can be staged there.
    __ubuf__ int32_t* destination = reinterpret_cast<__ubuf__ int32_t*>(ub.overlay.input_staging);
    if constexpr (DO_RESTORE_INDEX) {
        uint32_t remaining = topk;
        auto* index_low_ptr = index_low;
        auto* index_high_ptr = index_high;
        #pragma unroll 1
        for (uint32_t offset = 0; offset < topk; offset += NUM_BF16_PER_VEC) {
            vector_bool active = asc_update_mask_b16(remaining);
            vector_uint16_t low, high;
            asc_loadalign_postupdate(low, index_low_ptr, static_cast<int32_t>(NUM_BF16_PER_VEC));
            asc_loadalign_postupdate(high, index_high_ptr, static_cast<int32_t>(NUM_BF16_PER_VEC));
            restore_index(ub, low, high, offset, output_idx_offset, active);
        }
    } else {
        uint32_t remaining = topk;
        uint32_t valid_remaining = valid_count;
        auto* prepared_index_ptr = prepared_index;
        #pragma unroll 1
        for (uint32_t offset = 0; offset < topk; offset += NUM_U32_PER_VEC) {
            vector_bool active_mask = asc_update_mask_b32(remaining);
            vector_bool valid_mask = asc_update_mask_b32(valid_remaining);
            vector_int32_t index;
            asc_loadalign_postupdate(index, prepared_index_ptr,
                static_cast<int32_t>(NUM_U32_PER_VEC));
            vector_int32_t index_offset;
            asc_duplicate_scalar(index_offset, output_idx_offset, active_mask);
            // No asc_* C-API exposes MODE_MERGING for vadd; keep the raw intrinsic.
            vadd(index, index, index_offset, valid_mask, MODE_MERGING);
            asc_storealign_postupdate(destination, index, NUM_U32_PER_VEC, active_mask);
        }
    }
}

// Write the NaN sentinel index into every output lane. Only used when NaNs were detected
// and the caller asked not to abort, so both this VF and the extra UB->GM copy are
// exception-path costs; the common path never runs them.
template <uint32_t MAX_TOPK_, bool SORTED_INDEX_, typename ALGO_CONFIG>
__simd_vf__ inline void Kernel<MAX_TOPK_, SORTED_INDEX_, ALGO_CONFIG>::fill_nan_sentinel_vf(
    __ubuf__ Ub& ub, __ubuf__ int32_t* destination, uint32_t count) {
    vector_int32_t sentinel;
    vector_bool mask = asc_create_mask_b32(PAT_ALL);
    asc_duplicate_scalar(sentinel, int32_t(0x3F3F3F3F), mask);
    uint32_t remaining = count;
    #pragma unroll 1
    for (uint32_t offset = 0; offset < count; offset += NUM_U32_PER_VEC) {
        vector_bool active_mask = asc_update_mask_b32(remaining);
        asc_storealign_postupdate(destination, sentinel, NUM_U32_PER_VEC, active_mask);
    }
}

// Accumulate every value that has entered the buffer into the high-byte histogram
// without clearing it, which still yields the correct high-byte bucket. On each rebuild,
// only newly added values in the filtered buffer are accumulated. Clamp the counters to
// avoid overflow.
template <uint32_t MAX_TOPK_, bool SORTED_INDEX_, typename ALGO_CONFIG>
template <bool IS_INITIALIZE>
__simd_vf__ inline void Kernel<MAX_TOPK_, SORTED_INDEX_, ALGO_CONFIG>::build_high_histogram_vf(
    __ubuf__ Ub& ub, __ubuf__ bfloat16_t* values, uint32_t count, uint32_t keep_count) {
    __ubuf__ uint16_t* histogram = ub.high_histogram;
    vector_bool mask_u16 = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t hist_low, hist_high;
    if constexpr (IS_INITIALIZE) {
        asc_duplicate_scalar(hist_low, uint16_t(0), mask_u16);
        asc_duplicate_scalar(hist_high, uint16_t(0), mask_u16);
    } else {
        asc_loadalign(hist_low, histogram);
        asc_loadalign(hist_high, histogram, 128);
    }
    vector_uint8_t unused_prefix;
    accumulate_histogram<true, true>(hist_low, hist_high, values, count, unused_prefix);
    accumulate_nan_lane_count<IS_INITIALIZE>(ub, values, count);
    asc_min_scalar(hist_low, hist_low, static_cast<uint16_t>(keep_count + 1), mask_u16);
    asc_min_scalar(hist_high, hist_high, static_cast<uint16_t>(keep_count + 1), mask_u16);
    asc_storealign(histogram, hist_low, mask_u16);
    asc_storealign(histogram, hist_high, 128, mask_u16);
}

// Only instantiated for `SORTED_INDEX == true` tiers.
// Reorder the values according to the AscendC::Sort permutation, so that they line up
// with the sorted indices.
template <uint32_t MAX_TOPK_, bool SORTED_INDEX_, typename ALGO_CONFIG>
__simd_vf__ inline void Kernel<MAX_TOPK_, SORTED_INDEX_, ALGO_CONFIG>::get_sorted_value_vf(__ubuf__ Ub& ub, uint32_t topk) {
    __ubuf__ bfloat16_t* destination_value =
        reinterpret_cast<__ubuf__ bfloat16_t*>(ub.candidate_index_high);
    __ubuf__ bfloat16_t* source_value = ub.candidate_value;
    __ubuf__ uint16_t* permutation_ptr =
        reinterpret_cast<__ubuf__ uint16_t*>(ub.overlay.sort.permutation);
    uint32_t remaining = topk;
    #pragma unroll 1
    for (uint32_t offset = 0; offset < topk; offset += NUM_BF16_PER_VEC) {
        vector_bool mask = asc_update_mask_b16(remaining);
        vector_uint16_t position, unused_high_half;
        asc_loadalign_deintlv_postupdate(position, unused_high_half, permutation_ptr,
                                         2 * NUM_BF16_PER_VEC);
        vector_bfloat16_t value;
        asc_gather(value, source_value, position, mask);
        asc_storealign_postupdate(destination_value, value, NUM_BF16_PER_VEC, mask);
    }
}

/*
This VF has three call sites:
- During warmup, select the initial top-k candidates and establish the threshold.
- In regular scan rounds, append values satisfying !(value <= threshold) to the filtered
  buffer, and reduce the buffer back to k candidates (updating the threshold) when it
  exceeds FILTER_OVERFLOW_TRIGGER.
- On the last scan round, do the same and additionally finalize the selection.

This deliberately selects every NaN so it is retained and detected.
Split virtual indices are carried with the candidates; prepare_index_vf restores the real indices later.
*/
template <uint32_t MAX_TOPK_, bool SORTED_INDEX_, typename ALGO_CONFIG>
template <bool IS_WARMUP, bool GENERATE_INDEX, uint32_t GENERATED_INDEX_CAPACITY, bool IS_FINALIZE>
__simd_vf__ inline void Kernel<MAX_TOPK_, SORTED_INDEX_, ALGO_CONFIG>::select_candidates_vf(
    __ubuf__ Ub& ub, uint32_t keep_count, uint32_t warmup_source_count,
    uint32_t filter_source_count, uint32_t filter_index_base, uint32_t filter_stage) {
    constexpr uint32_t FILTER_OVERFLOW_TRIGGER = MAX_TOPK + FILTERED_CAPACITY;
    // Warmup and streaming rounds share the same source and destination: the candidate
    // value/low/high fields (during warmup the sampled pages live in the value field).
    __ubuf__ bfloat16_t* source_value = ub.candidate_value;
    __ubuf__ bfloat16_t* destination_value = ub.candidate_value;
    __ubuf__ uint16_t* destination_index_low = ub.candidate_index_low;
    __ubuf__ uint16_t* destination_index_high = ub.candidate_index_high;
    __ubuf__ uint16_t* temporary_position = ub.temporary_position;
    vector_bool mask_u16 = asc_create_mask_b16(PAT_ALL);

    uint32_t source_count = warmup_source_count;
    if constexpr (!IS_WARMUP) {
        source_count = ub.state.result_count;
    }
    // A scan round first appends the low indices (the low 2 bytes of each index) of values above
    // the threshold to the filtered buffer. All values in the same block share one high index, so
    // gather their values by low index, fill in that high index, and pad the result to 32B for
    // subsequent vector loads/stores.
    if constexpr (!IS_WARMUP) {
        const uint32_t destination_count = source_count;
        auto* index_low_output = destination_index_low + destination_count;
        vector_store_unalign index_low_state;
        asc_squeeze_and_storeunalign_init();
        vector_uint16_t threshold_bits;
        asc_loadalign_brc(threshold_bits, ub.threshold);
        __ubuf__ bfloat16_t* filter_source = ub.overlay.input_staging + filter_stage * BLOCK_SIZE;
        auto* filter_source_ptr = filter_source;

        vector_uint16_t index_low, packed_low;
        // `filter_index_base` is truncated to its low 16 bits on purpose: the high bits
        // travel separately in `index_high`, so the 16-bit arange wraps like the old code.
        asc_arange((vector_int16_t&)index_low, static_cast<int16_t>(filter_index_base));
        #pragma unroll 1
        for (uint32_t offset = 0; offset < filter_source_count; offset += NUM_BF16_PER_VEC) {
            vector_bfloat16_t value;
            asc_loadalign_postupdate(value, filter_source_ptr, NUM_BF16_PER_VEC);
            vector_bool selected;
            vector_bool less_equal;
            asc_le(less_equal, value, reinterpret_cast<vector_bfloat16_t&>(threshold_bits), mask_u16);
            asc_not(selected, less_equal, mask_u16);
            asc_squeeze_and_storeunalign(index_low_output, packed_low, index_low_state, index_low,
                                          selected);
            asc_add_scalar(index_low, index_low, NUM_BF16_PER_VEC, mask_u16);
        }
        asc_squeeze_and_storeunalign_finalize(index_low_output, index_low_state);
        asc_mem_bar(VST_VLD);
        auto* count_scratch = reinterpret_cast<__ubuf__ uint32_t*>(ub.histogram);
        // `asc_get_squeeze_status()` is `__aicore__`-only (PIPE_S), so the AR count is spilled
        // to UB by the VF-side wrapper and read back by the scalar code after the barriers.
        asc_storealign_squeeze_status(count_scratch);
        asc_mem_bar(VST_LD);

        source_count = destination_count + count_scratch[0] / sizeof(uint16_t);
        uint32_t remaining = source_count - destination_count;
        auto* gather_base = filter_source - static_cast<uint16_t>(filter_index_base);
        vector_uint16_t index_high;
        asc_duplicate_scalar(index_high, static_cast<uint16_t>(filter_index_base >> 16), mask_u16);

        auto* index_low_in_ptr = destination_index_low + destination_count;
        auto* destination_value_out_ptr = destination_value + destination_count;
        auto* destination_index_high_out_ptr = destination_index_high + destination_count;
        uint32_t offset = destination_count;
        for (; remaining >= NUM_BF16_PER_VEC;
             offset += NUM_BF16_PER_VEC, remaining -= NUM_BF16_PER_VEC) {
            vector_uint16_t current_index_low;
            vector_bfloat16_t gathered_value;
            asc_loadalign_postupdate(current_index_low, index_low_in_ptr, NUM_BF16_PER_VEC);
            asc_gather(gathered_value, gather_base, current_index_low, mask_u16);
            asc_storealign_postupdate(destination_value_out_ptr, gathered_value, NUM_BF16_PER_VEC, mask_u16);
            asc_storealign_postupdate(destination_index_high_out_ptr, index_high, NUM_BF16_PER_VEC, mask_u16);
        }
        if (remaining != 0) {
            uint32_t aligned_remaining = aligned(remaining, VST_VLD_ALIGN_ELEMENTS);
            vector_bool tail = asc_update_mask_b16(remaining);
            vector_bool aligned_tail = asc_update_mask_b16(aligned_remaining);
            vector_uint16_t current_index_low;
            vector_bfloat16_t gathered_value;
            asc_loadalign(current_index_low, destination_index_low, offset);
            asc_gather(gathered_value, gather_base, current_index_low, tail);
            vector_uint16_t padding_value;
            asc_duplicate_scalar(padding_value, uint16_t(0xff80), mask_u16);
            asc_select(reinterpret_cast<vector_uint16_t&>(gathered_value),
                 reinterpret_cast<vector_uint16_t&>(gathered_value), padding_value, tail);
            asc_storealign(destination_value, gathered_value, offset, aligned_tail);
            asc_storealign(destination_index_high, index_high, offset, tail);
            source_count = aligned(source_count, VST_VLD_ALIGN_ELEMENTS);
        }
    }
    if (IS_WARMUP || source_count > FILTER_OVERFLOW_TRIGGER || IS_FINALIZE) {
        if constexpr (!IS_WARMUP)
            asc_mem_bar(VST_VLD);
        vector_uint16_t hist_low, hist_high;
        // For radix selection, maintain a clamped high-byte histogram of all values scanned so far.
        // Each rebuild adds only the newly appended filtered values; values discarded from the
        // candidate buffer are intentionally not removed. This historical histogram determines the
        // global high-byte threshold bucket.
        asc_loadalign(hist_low, ub.high_histogram);
        asc_loadalign(hist_high, ub.high_histogram, TOPK_HISTOGRAM_BINS / 2);
        if constexpr (!IS_WARMUP) {
            const uint32_t histogram_begin = aligned(keep_count, VST_VLD_ALIGN_ELEMENTS);
            if (source_count > histogram_begin) {
                vector_uint8_t unused_prefix;
                accumulate_histogram<true, true>(
                    hist_low, hist_high, source_value + histogram_begin,
                    source_count - histogram_begin, unused_prefix);
                accumulate_nan_lane_count<false>(ub, source_value + histogram_begin,
                                                 source_count - histogram_begin);
                vector_uint16_t counter_limit;
                asc_duplicate_scalar(counter_limit, static_cast<uint16_t>(keep_count + 1), mask_u16);
                asc_min(hist_low, hist_low, counter_limit, mask_u16);
                asc_min(hist_high, hist_high, counter_limit, mask_u16);
                asc_storealign(ub.high_histogram, hist_low, mask_u16);
                asc_storealign(ub.high_histogram, hist_high, TOPK_HISTOGRAM_BINS / 2, mask_u16);
            }
        }

        // Radix-select the BF16 threshold from the high- and low-byte histograms, then compute how
        // many values equal to it must be kept. This runs only once per rebuild, so these SIMD
        // operations are not aggressively optimized.
        vector_uint16_t threshold_key, equal_limit, zero, one;
        asc_duplicate_scalar(zero, uint16_t(0), mask_u16);
        asc_duplicate_scalar(one, uint16_t(1), mask_u16);
        radix_cutoff(hist_low, hist_high, source_value, source_count, keep_count, threshold_key, equal_limit);
        asc_storealign_1st(ub.threshold, threshold_key);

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
        #pragma unroll 1
        for (uint32_t offset = 0; offset < source_count; offset += NUM_BF16_PER_VEC) {
            vector_bool active = asc_update_mask_b16(remaining);
            vector_bfloat16_t value;
            asc_loadalign_postupdate(value, source_value_ptr,
                                     static_cast<int32_t>(NUM_BF16_PER_VEC));
            vector_uint16_t value_compare;
            // Compare value > threshold (with +0 > -0). Let mask = threshold >= 0 ? 0 : 0x7fff,
            // value_compare = reinterpret<int16>(value) ^ mask, and
            // threshold_compare = reinterpret<int16>(threshold) ^ mask. For finite BF16 values,
            // value > threshold iff value_compare > threshold_compare, with +0 ordered above -0.
            asc_xor(value_compare, reinterpret_cast<vector_uint16_t&>(value), compare_mask, active);
            vector_bool is_greater, is_equal;
            asc_gt(is_greater, reinterpret_cast<vector_int16_t&>(value_compare),
                    reinterpret_cast<vector_int16_t&>(threshold_compare), active);
            asc_eq(is_equal, reinterpret_cast<vector_int16_t&>(value_compare),
                    reinterpret_cast<vector_int16_t&>(threshold_compare), active);
            vector_uint16_t equal_prefix = zero;
            asc_unsqueeze(equal_prefix, is_equal);
            // No asc_* C-API exposes MODE_MERGING for vadd; keep the raw intrinsic.
            vadd(equal_prefix, equal_prefix, one, is_equal, MODE_MERGING);
            asc_add(equal_prefix, equal_prefix, equal_seen, mask_u16);
            vector_bool take_equal;
            asc_ge(take_equal, equal_limit, equal_prefix, is_equal);
            vector_bool selected;
            asc_or(selected, is_greater, take_equal, active);
            vector_uint16_t packed_position;
            asc_squeeze_and_storeunalign(position_output, packed_position, position_state, position,
                                          selected);
            asc_duplicate_highest(equal_seen, equal_prefix, mask_u16);
            asc_add_scalar(position, position, NUM_BF16_PER_VEC, mask_u16);
        }
        asc_squeeze_and_storeunalign_finalize(position_output, position_state);
        asc_mem_bar(VST_VLD);

        remaining = keep_count;
        vector_uint16_t index_high;
        if constexpr (GENERATE_INDEX) {
            static_assert(GENERATED_INDEX_CAPACITY <= (uint32_t(1) << 16),
                          "generated virtual index high must be zero");
            asc_duplicate_scalar(index_high, uint16_t(0), mask_u16);
        }
        auto* temporary_position_ptr = temporary_position;
        auto* keep_destination_value_ptr = destination_value;
        auto* keep_destination_index_low_ptr = destination_index_low;
        auto* keep_destination_index_high_ptr = destination_index_high;
        for (uint32_t offset = 0; offset < keep_count; offset += NUM_BF16_PER_VEC) {
            vector_bool mask = asc_update_mask_b16(remaining);
            vector_uint16_t index_low;
            asc_loadalign_postupdate(index_low, temporary_position_ptr,
                                     static_cast<int32_t>(NUM_BF16_PER_VEC));
            vector_bfloat16_t value;
            asc_gather(value, source_value, index_low, mask);
            if (offset + NUM_BF16_PER_VEC > keep_count) {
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
                                      static_cast<int32_t>(NUM_BF16_PER_VEC), mask_u16);
            if constexpr (!GENERATE_INDEX) {
                asc_gather(index_high, ub.candidate_index_high, index_low, mask);
                asc_gather(index_low, ub.candidate_index_low, index_low, mask);
            }
            asc_storealign_postupdate(keep_destination_index_low_ptr, index_low,
                                      static_cast<int32_t>(NUM_BF16_PER_VEC), mask);
            asc_storealign_postupdate(keep_destination_index_high_ptr, index_high,
                                      static_cast<int32_t>(NUM_BF16_PER_VEC), mask);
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
        if constexpr (!IS_WARMUP)
            source_count = aligned_keep_count;
    }
    if constexpr (!IS_WARMUP)
        ub.state.result_count = source_count;
}

// Prepare the output directly when the number of valid elements does not exceed top-k.
template <uint32_t MAX_TOPK_, bool SORTED_INDEX_, typename ALGO_CONFIG>
template <bool RETURN_VALUE>
__simd_vf__ inline void Kernel<MAX_TOPK_, SORTED_INDEX_, ALGO_CONFIG>::prepare_short_row_vf(__ubuf__ Ub& ub,
                                                                   uint32_t valid_count,
                                                                   uint32_t topk,
                                                                   uint16_t value_fill_bits,
                                                                   int32_t index_fill) {
    vector_bool full_mask = asc_create_mask_b16(PAT_ALL);
    accumulate_nan_lane_count<true>(ub, ub.overlay.input_staging, valid_count);
    if constexpr (RETURN_VALUE) {
        __ubuf__ bfloat16_t* source_ptr = ub.overlay.input_staging;
        __ubuf__ bfloat16_t* destination_value_out_ptr = ub.candidate_value;
        vector_uint16_t index;
        vector_bfloat16_t full_fill_value_vec;
        asc_arange((vector_int16_t&)index, 0);
        asc_duplicate_scalar((vector_uint16_t&)full_fill_value_vec, value_fill_bits);
        #pragma unroll 1
        for (uint32_t offset = 0; offset < topk; offset += NUM_BF16_PER_VEC) {
            vector_bfloat16_t value;
            asc_loadalign_postupdate(value, source_ptr, NUM_BF16_PER_VEC);
            vector_bool need_fill_mask;
            asc_ge_scalar(need_fill_mask, index, valid_count, full_mask);
            asc_add_scalar(index, index, NUM_BF16_PER_VEC, full_mask);
            asc_select(value, full_fill_value_vec, value, need_fill_mask);
            asc_storealign_postupdate(destination_value_out_ptr, value,
                                      NUM_BF16_PER_VEC, full_mask);
        }
    }

    __ubuf__ int32_t* destination_index =
        reinterpret_cast<__ubuf__ int32_t*>(ub.candidate_index_low);
    auto* destination_index_out_ptr = destination_index;
    vector_bool full_mask_b32 = asc_create_mask_b32(PAT_ALL);
    vector_int32_t index_lane;
    vector_int32_t full_fill_index_vec;
    asc_arange(index_lane, 0);
    asc_duplicate_scalar(full_fill_index_vec, index_fill, full_mask_b32);
    #pragma unroll 1
    for (uint32_t offset = 0; offset < topk; offset += NUM_U32_PER_VEC) {
        vector_int32_t index;
        vector_bool need_fill_mask;
        asc_ge_scalar(need_fill_mask, index_lane, static_cast<int32_t>(valid_count),
                      full_mask_b32);
        asc_select(index, full_fill_index_vec, index_lane, need_fill_mask);
        asc_add_scalar(index_lane, index_lane, static_cast<int32_t>(NUM_U32_PER_VEC),
                       full_mask_b32);
        asc_storealign_postupdate(destination_index_out_ptr, index,
                                  static_cast<int32_t>(NUM_U32_PER_VEC), full_mask_b32);
    }
}


// Decode Reindex: one 16K BF16 row fits in UB. Unlike a stable-index radix
// select, allocate cutoff ties in DeepSelect visit order, then emit in compact
// index order. No sort or permutation is required after selection.
using ResidentDecode = Kernel<512, true, ALGO_512_SHORT_SEQ>;
constexpr uint32_t kResidentWidth = decode_index::kPoolBlocks * 8;
static_assert(kResidentWidth <= ResidentDecode::CANDIDATE_ELEMENTS);
static_assert(kResidentWidth <= 65535);

__simd_vf__ inline void resident_decode_select(__ubuf__ ResidentDecode::Ub& ub, uint32_t length, uint32_t pages) {
    auto* scores = ub.candidate_value;
    const vector_bool full = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t zero, one, lo, hi, pivot, limit;
    asc_duplicate_scalar(zero, uint16_t(0), full);
    asc_duplicate_scalar(one, uint16_t(1), full);
    lo = hi = zero;
    vector_uint8_t unused;
    accumulate_histogram<true, true>(lo, hi, scores, length, unused);
    ResidentDecode::accumulate_nan_lane_count<true>(ub, scores, length);
    radix_cutoff(lo, hi, scores, length, 512, pivot, limit);
    asc_storealign_1st(ub.threshold, pivot);

    asc_mem_bar(VST_LD);
    const uint16_t magnitude = ub.threshold[0] & 0x7fff;
    if (ub.state.nan_lane_count || !magnitude || magnitude >= 0x7f80)
        return;

    // A streaming top-k keeps the earliest ties at its current pivot. If the
    // pivot subsequently increases, it has never discarded a tie at the new
    // pivot. Thus the final tie budget follows the original visit order.
    // One native predicate (32 bytes) records 128 BF16 lanes, including the
    // active mask of a partial final vector. Page starts are 128-lane aligned.
    auto* masks = reinterpret_cast<__ubuf__ uint32_t*>(ub.candidate_index_low);
    constexpr uint32_t predicate_words = 32 / sizeof(uint32_t);
    vector_uint16_t seen = zero;
    for (uint16_t page = 0; page < pages; ++page) {
        const uint32_t start = ub.shuffle_page_ids[page * 2];
        uint32_t remaining = ub.shuffle_page_ids[page * 2 + 1];
        const uint32_t end = start + remaining;
        for (uint32_t off = start; off < end; off += NUM_BF16_PER_VEC) {
            vector_bfloat16_t v;
            vector_bool active = asc_update_mask_b16(remaining), greater, equal, take, selected;
            asc_loadalign(v, scores + off);
            asc_gt(greater, v, reinterpret_cast<vector_bfloat16_t&>(pivot), active);
            asc_eq(equal, v, reinterpret_cast<vector_bfloat16_t&>(pivot), active);
            vector_uint16_t ordinal = zero;
            asc_unsqueeze(ordinal, equal);
            vadd(ordinal, ordinal, one, equal, MODE_MERGING);
            asc_add(ordinal, ordinal, seen, full);
            asc_ge(take, limit, ordinal, equal);
            asc_or(selected, greater, take, active);
            asc_duplicate_highest(seen, ordinal, full);
            asc_storealign(masks + off / NUM_BF16_PER_VEC * predicate_words, selected);
        }
    }
    asc_mem_bar(VST_VLD);
    vector_uint16_t position;
    asc_arange(reinterpret_cast<vector_int16_t&>(position), int16_t(0));
    auto* dst = ub.temporary_position;
    vector_store_unalign state;
    asc_squeeze_and_storeunalign_init();
    for (uint32_t off = 0; off < length; off += NUM_BF16_PER_VEC) {
        vector_bool selected;
        vector_uint16_t packed;
        asc_loadalign(selected, masks + off / NUM_BF16_PER_VEC * predicate_words);
        asc_squeeze_and_storeunalign(dst, packed, state, position, selected);
        asc_add_scalar(position, position, uint16_t(NUM_BF16_PER_VEC), full);
    }
    asc_squeeze_and_storeunalign_finalize(dst, state);
    asc_mem_bar(VST_VLD);
    auto* output = reinterpret_cast<__ubuf__ int32_t*>(ub.overlay.input_staging);
    for (uint16_t off = 0; off < 512; off += NUM_BF16_PER_VEC) {
        vector_uint16_t pos, low, high;
        asc_loadalign(pos, ub.temporary_position + off);
        asc_intlv(low, high, pos, zero);
        asc_storealign(output + off, reinterpret_cast<vector_int32_t&>(low), asc_create_mask_b32(PAT_ALL));
        asc_storealign(output + off + 64, reinterpret_cast<vector_int32_t&>(high), asc_create_mask_b32(PAT_ALL));
    }
}

__aicore__ inline bool try_resident_decode(const RowArgs& row) {
    using namespace decode_index;
    using Ub = ResidentDecode::Ub;
    if (row.valid_len <= kIndexWidth || row.valid_len > kResidentWidth)
        return false;
    auto& ub = *reinterpret_cast<__ubuf__ Ub*>(0);
    const uint64_t hash = ld_dev(reinterpret_cast<__gm__ uint64_t*>(row.row_in), int16_t(0));
    const ShufflePermutationGenerator<2, 2048> permutation{row.valid_len, hash ^ row.valid_len};
    for (uint32_t p = 0; p < permutation.num_pages; ++p) {
        const ShufflePage visit = permutation.get_page_id(p);
        ub.shuffle_page_ids[2 * p] = visit.start_offset;
        ub.shuffle_page_ids[2 * p + 1] = visit.len;
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    auto pool = reinterpret_cast<__ubuf__ int32_t*>(Ub::SORT_END);
    auto pages = pool + kPoolBlocks;
    const auto load = [](auto dst, auto src, uint32_t bytes) __aicore__ {
        copy_gm_to_ubuf_align_v2(dst, src, 0, 1, bytes, 0, 0, false,
            static_cast<uint8_t>(LD_L2CacheType::L2_CACHE_HINT_NOTALLOC_CLEAN), bytes, bytes);
    };
    load(ub.candidate_value, row.row_in, row.valid_len * sizeof(bfloat16_t));
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    load(pool, row.pool, row.capacity * sizeof(int32_t));
    load(pages, row.pages, row.width * sizeof(int32_t));
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    resident_decode_select(ub, row.valid_len, permutation.num_pages);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    // Streaming filtering compares signed zeros numerically; -inf is also its
    // padding sentinel. Delegate exceptional pivots and NaNs to the original path.
    const uint16_t magnitude = ub.threshold[0] & 0x7fff;
    if (ub.state.nan_lane_count || !magnitude || magnitude >= 0x7f80)
        return false;
    auto* indices = reinterpret_cast<__ubuf__ int32_t*>(ub.overlay.input_staging);
    if (row.page_rows == 128)
        map_decode_row<7, true>(indices, pool, pages, indices, kIndexWidth, row.capacity, row.width);
    else
        map_decode_row<6, true>(indices, pool, pages, indices, kIndexWidth, row.capacity, row.width);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm_align_v2(row.row_out_index, indices, 0, 1, kIndexWidth * sizeof(int32_t),
        static_cast<uint8_t>(ST_L2CacheType::L2_CACHE_HINT_NORMAL_FV), kIndexWidth * sizeof(int32_t),
        kIndexWidth * sizeof(int32_t));
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    return true;
}

template <uint32_t MAX_TOPK_, bool SORTED_INDEX_, typename ALGO_CONFIG>
__aicore__ inline void Kernel<MAX_TOPK_, SORTED_INDEX_, ALGO_CONFIG>::run(const RowArgs& row) {
    // Unpack the per-row arguments once, so the body below reads like the algorithm.
    const uint32_t valid_len = row.valid_len;
    const uint32_t topk = row.topk;
    __gm__ bfloat16_t* row_in = row.row_in;
    __gm__ bfloat16_t* row_out_value = row.row_out_value;
    __gm__ int32_t* row_out_index = row.row_out_index;
    const int32_t output_idx_offset = row.output_idx_offset;
    const bool return_value = row.return_value;
    const int32_t idx_oob_fill = row.idx_oob_fill;
    const uint16_t value_oob_fill_bits = row.value_oob_fill_bits;

    // The UB plan is a lens over raw UB: base address 0, so offsets are addresses.
    // Two steps instead of one so the compiler does not warn about the null
    // dereference: the "pointer" is never really dereferenced, it only carries the type.
    __ubuf__ Ub* ub_ptr = reinterpret_cast<__ubuf__ Ub*>(0);
    __ubuf__ Ub& ub = *ub_ptr;

    // V -> MTE2: the stage buffer has been consumed and MTE2 may refill it.
    event_t stage_free_events[NUM_STAGES];
    event_t warmup_events[NUM_WARMUP_PAGES];
    for (uint32_t stage = 0; stage < NUM_STAGES; ++stage) {
        stage_free_events[stage] = event_t(Flags::INPUT_STAGE_FREE_BASE + stage);
        // Prime the free counters so the first round's wait_flag() can pair with a set.
        set_flag(PIPE_V, PIPE_MTE2, stage_free_events[stage]);
    }
    // MTE2 -> V: one named ID per warmup page, in a range disjoint from the stages.
    for (uint32_t page = 0; page < NUM_WARMUP_PAGES; ++page)
        warmup_events[page] = event_t(Flags::WARMUP_PAGE_FULL_BASE + page);

    if (valid_len <= topk) {
        if (valid_len != 0) {
            static_assert(MAX_TOPK * sizeof(bfloat16_t) <= sizeof(ub.overlay.input_staging));
            wait_flag(PIPE_V, PIPE_MTE2, stage_free_events[0]);
            copy_gm_to_ubuf_align_v2(ub.overlay.input_staging, row_in, 0, 1,
                                     valid_len * sizeof(bfloat16_t), 0, 0, false,
                                     static_cast<uint8_t>(
                                         LD_L2CacheType::L2_CACHE_HINT_NOTALLOC_CLEAN),
                                     valid_len * sizeof(bfloat16_t),
                                     valid_len * sizeof(bfloat16_t));
            event_t stage_full = event_t(Flags::INPUT_STAGE_FULL_BASE);
            set_flag(PIPE_MTE2, PIPE_V, stage_full);
            wait_flag(PIPE_MTE2, PIPE_V, stage_full);
        }
        if (return_value)
            prepare_short_row_vf<true>(ub, valid_len, topk, value_oob_fill_bits,
                                            static_cast<int32_t>(idx_oob_fill));
        else
            prepare_short_row_vf<false>(ub, valid_len, topk, value_oob_fill_bits,
                                             static_cast<int32_t>(idx_oob_fill));
        if (valid_len != 0)
            set_flag(PIPE_V, PIPE_MTE2, stage_free_events[0]);
    } else {
        const uint32_t num_shuffle_pages = ceil_div(valid_len, SHUFFLE_PAGE_SIZE);
        ascendc_assert(num_shuffle_pages <= MAX_SHUFFLE_PAGES, "topk shuffle page map overflow");
        const uint64_t input_hash = ld_dev(reinterpret_cast<__gm__ uint64_t*>(row_in), int16_t(0));
        const uint64_t permutation_seed = input_hash ^ uint64_t(valid_len);
        const ShufflePermutationGenerator<NUM_WARMUP_PAGES, SHUFFLE_PAGE_SIZE> permutation{
            valid_len, permutation_seed};
        const uint32_t num_warmup_pages =
            num_shuffle_pages < NUM_WARMUP_PAGES ? num_shuffle_pages : NUM_WARMUP_PAGES;

        uint32_t num_warmup_elements = 0;
        #pragma unroll 1
        for (uint32_t logical_page_id = 0; logical_page_id < num_warmup_pages; ++logical_page_id) {
            const ShufflePage physical_page = permutation.get_page_id(logical_page_id);
            const uint32_t page_offset = physical_page.start_offset;
            const uint32_t page_count = physical_page.len;
            auto* warmup_destination = ub.candidate_value + logical_page_id * SHUFFLE_PAGE_SIZE;
            copy_gm_to_ubuf_align_v2(warmup_destination, row_in + page_offset, 0, 1,
                                     page_count * sizeof(bfloat16_t), 0, 0, false,
                                     static_cast<uint8_t>(
                                         LD_L2CacheType::L2_CACHE_HINT_NOTALLOC_CLEAN),
                                     page_count * sizeof(bfloat16_t),
                                     page_count * sizeof(bfloat16_t));
            set_flag(PIPE_MTE2, PIPE_V, warmup_events[logical_page_id]);
            wait_flag(PIPE_MTE2, PIPE_V, warmup_events[logical_page_id]);
            if (logical_page_id == 0)
                build_high_histogram_vf<true>(ub, warmup_destination, page_count, topk);
            else
                build_high_histogram_vf<false>(ub, warmup_destination, page_count, topk);
            ub.shuffle_page_ids[logical_page_id] = static_cast<uint16_t>(page_offset / 128);
            num_warmup_elements += page_count;
        }

        // The page map is written by the scalar core and read by the vector core, and the two run concurrently, so the hand-off needs an explicit S->V event. Signal it as soon as the stores are issued and only wait right before the first VF that reads the map.
        event_t page_map_ready = event_t(Flags::PAGE_MAP_READY);
        set_flag(PIPE_S, PIPE_V, page_map_ready);

        const uint32_t stable_pages = num_shuffle_pages - num_warmup_pages;
        const uint32_t stable_blocks = ceil_div(stable_pages, PAGES_PER_BLOCK);
        wait_flag(PIPE_S, PIPE_V, page_map_ready);
        // `IS_WARMUP` already forces the radix rebuild below, so there is no
        // separate "finalize" variant to pick here.
        select_candidates_vf<true, true, WARMUP_ELEMENTS>(ub, topk, num_warmup_elements,
                                                                    0, 0, 0);
        ub.state.result_count = aligned(topk, VST_VLD_ALIGN_ELEMENTS);
        for (uint32_t stable_idx = 0; stable_idx < stable_blocks; ++stable_idx) {
            const uint32_t stage = stable_idx % NUM_STAGES;
            wait_flag(PIPE_V, PIPE_MTE2, stage_free_events[stage]);
            auto* block_destination = ub.overlay.input_staging + stage * BLOCK_SIZE;
            uint32_t count = 0;
            for (uint32_t page = 0; page < PAGES_PER_BLOCK; ++page) {
                const uint32_t logical_page_id =
                    num_warmup_pages + stable_idx * PAGES_PER_BLOCK + page;
                if (logical_page_id >= num_shuffle_pages)
                    break;
                const ShufflePage physical_page = permutation.get_page_id(logical_page_id);
                const uint32_t page_offset = physical_page.start_offset;
                const uint32_t page_count = physical_page.len;
                copy_gm_to_ubuf_align_v2(
                    block_destination + page * SHUFFLE_PAGE_SIZE, row_in + page_offset, 0, 1,
                    page_count * sizeof(bfloat16_t), 0, 0, false,
                    static_cast<uint8_t>(LD_L2CacheType::L2_CACHE_HINT_NOTALLOC_CLEAN),
                    page_count * sizeof(bfloat16_t), page_count * sizeof(bfloat16_t));
                // Block-aligned virtual page id (see SHUFFLE_PAGE_CAPACITY).
                const uint32_t virtual_page_id = (stable_idx + 1) * PAGES_PER_BLOCK + page;
                ub.shuffle_page_ids[virtual_page_id] =
                    static_cast<uint16_t>(page_offset / 128);
                count += page_count;
            }
            set_flag(PIPE_S, PIPE_V, page_map_ready);
            event_t stage_full = event_t(Flags::INPUT_STAGE_FULL_BASE + stage);
            set_flag(PIPE_MTE2, PIPE_V, stage_full);
            wait_flag(PIPE_MTE2, PIPE_V, stage_full);
            // Keep virtual indices block-aligned so one filtered block never crosses
            // a 64K boundary and can share one index-high value.
            const uint32_t index_base = (stable_idx + 1) * BLOCK_SIZE;
            const bool finalize = stable_idx + 1 == stable_blocks;
            wait_flag(PIPE_S, PIPE_V, page_map_ready);
            if (finalize)
                select_candidates_vf<false, false, 0, true>(ub, topk, 0, count, index_base,
                                                                stage);
            else
                select_candidates_vf<false, false, 0, false>(ub, topk, 0, count, index_base, stage);
            set_flag(PIPE_V, PIPE_MTE2, stage_free_events[stage]);
        }
    }

    // A persistent PyPTO AIV reuses these event IDs on the next row or task.
    // Even stages that handled no input still hold their initial free credit.
    for (uint32_t stage = 0; stage < NUM_STAGES; ++stage)
        wait_flag(PIPE_V, PIPE_MTE2, stage_free_events[stage]);

    // All input-staging credits have been drained. While V prepares/sorts
    // indices, prefetch the Decode mapping into the unused tail of that overlay.
    using namespace decode_index;
    auto pool = reinterpret_cast<__ubuf__ int32_t*>(Ub::SORT_END);
    auto pages = reinterpret_cast<__ubuf__ int32_t*>(Ub::SORT_END + kPoolBlocks * sizeof(int32_t));
    if constexpr (MAX_TOPK == kIndexWidth) {
        static_assert(Ub::SORT_END + (kPoolBlocks + kMaxPages) * sizeof(int32_t) <= UB_END);
        if (row.pool != nullptr) {
            const uint32_t pool_bytes = row.capacity * sizeof(int32_t), page_bytes = row.width * sizeof(int32_t);
            copy_gm_to_ubuf_align_v2(pool, row.pool, 0, 1, pool_bytes, 0, 0, false,
                static_cast<uint8_t>(LD_L2CacheType::L2_CACHE_HINT_NOTALLOC_CLEAN), pool_bytes, pool_bytes);
            copy_gm_to_ubuf_align_v2(pages, row.pages, 0, 1, page_bytes, 0, 0, false,
                static_cast<uint8_t>(LD_L2CacheType::L2_CACHE_HINT_NOTALLOC_CLEAN), page_bytes, page_bytes);
            set_flag(PIPE_MTE2, PIPE_V, event_t(Flags::INPUT_STAGE_FULL_BASE));
        }
    }

    const bool do_restore_index = valid_len > topk;
    const bool sort_index = topk > 1 && valid_len > topk &&
                            ceil_div(valid_len, SHUFFLE_PAGE_SIZE) > NUM_WARMUP_PAGES;
    // Prepared indices are staged in the (now idle) input staging region.
    __ubuf__ int32_t* output_index =
        reinterpret_cast<__ubuf__ int32_t*>(ub.overlay.input_staging);
    if (do_restore_index)
        prepare_index_vf<true>(ub, topk, min(valid_len, topk), output_idx_offset);
    else
        prepare_index_vf<false>(ub, topk, min(valid_len, topk), output_idx_offset);

    // The candidate value field is what gets written out; sorted-index tiers replace it
    // with the values gathered in index order (into the borrowed high-index field).
    __ubuf__ bfloat16_t* output_value = ub.candidate_value;
    if constexpr (SORTED_INDEX) {
        if (sort_index) {
            LocalTensor<int32_t> source_index_tensor(TPosition::VECCALC, INPUT_OFFSET,
                                                     MAX_TOPK);
            LocalTensor<int32_t> sorted_index_tensor(TPosition::VECCALC, Ub::SORTED_INDEX_OFFSET,
                                                     MAX_TOPK);
            LocalTensor<uint32_t> permutation_tensor(TPosition::VECCALC,
                                                     Ub::SORT_PERMUTATION_OFFSET,
                                                     MAX_TOPK);
            LocalTensor<uint8_t> temporary_tensor(TPosition::VECCALC, Ub::SORT_TEMPORARY_OFFSET,
                                                  SORT_TEMPORARY_BYTES);
            AscendC::Sort<int32_t, true, DEFAULT_SORT_CONFIG>(
                sorted_index_tensor, permutation_tensor, source_index_tensor, temporary_tensor,
                topk);
            if (return_value) {
                get_sorted_value_vf(ub, topk);
                output_value = reinterpret_cast<__ubuf__ bfloat16_t*>(ub.candidate_index_high);
            }
            output_index = reinterpret_cast<__ubuf__ int32_t*>(Ub::SORTED_INDEX_OFFSET);
        }
    }

    if constexpr (MAX_TOPK == kIndexWidth) {
        if (row.pool != nullptr) {
            wait_flag(PIPE_MTE2, PIPE_V, event_t(Flags::INPUT_STAGE_FULL_BASE));
            const int32_t limit = min(valid_len, topk);
            if (row.page_rows == 128)
                map_decode_row<7, true>(output_index, pool, pages, output_index, limit, row.capacity, row.width);
            else
                map_decode_row<6, true>(output_index, pool, pages, output_index, limit, row.capacity, row.width);
        }
    }

    event_t output_ready = event_t(Flags::OUTPUT_READY);
    set_flag(PIPE_V, PIPE_MTE3, output_ready);
    wait_flag(PIPE_V, PIPE_MTE3, output_ready);
    if (return_value) {
        copy_ubuf_to_gm_align_v2(
            row_out_value, output_value, 0, 1, topk * sizeof(bfloat16_t),
            static_cast<uint8_t>(ST_L2CacheType::L2_CACHE_HINT_NORMAL_FV),
            topk * sizeof(bfloat16_t), topk * sizeof(bfloat16_t));
    }
    copy_ubuf_to_gm_align_v2(
        row_out_index, output_index, 0, 1, topk * sizeof(int32_t),
        static_cast<uint8_t>(ST_L2CacheType::L2_CACHE_HINT_NORMAL_FV),
        topk * sizeof(int32_t), topk * sizeof(int32_t));

    // Decide on NaN only after every launch has been issued: the scalar core has nothing
    // left to submit, so the V->S wait does not leave the vector pipeline idle. Checking
    // earlier would serialize the common path behind the wait for ~4% on small rows.
    event_t nan_lane_count_ready = event_t(Flags::NAN_LANE_COUNT_READY);
    set_flag(PIPE_V, PIPE_S, nan_lane_count_ready);
    wait_flag(PIPE_V, PIPE_S, nan_lane_count_ready);
    const bool has_nan = ub.state.nan_lane_count != 0;
    if (has_nan) {
        if (row.abort_when_nan_found) {
            printf("[topk_select] NaN detected at batch index %u\n", get_block_idx());
            trap();
        } else {
            // Exception path: the index output in GM was already written with the regular
            // indices, so overwrite it with the NaN sentinel and copy it again. The first copy may
            // still be reading `output_index`, so drain every pipe before rewriting it; the
            // barrier sits inside this branch, so the common path never pays for it.
            PipeBarrier<PIPE_ALL>();
            fill_nan_sentinel_vf(ub, output_index, topk);
            event_t sentinel_ready = event_t(Flags::OUTPUT_READY);
            set_flag(PIPE_V, PIPE_MTE3, sentinel_ready);
            wait_flag(PIPE_V, PIPE_MTE3, sentinel_ready);
            copy_ubuf_to_gm_align_v2(
                row_out_index, output_index, 0, 1, topk * sizeof(int32_t),
                static_cast<uint8_t>(ST_L2CacheType::L2_CACHE_HINT_NORMAL_FV),
                topk * sizeof(int32_t), topk * sizeof(int32_t));
        }
    }
}

}  // namespace topk_select_ascend

// ===========================================================================
// PyPTO ABI shim. The only integration code in this file.
// ===========================================================================
namespace {
template <typename T>
__aicore__ inline __gm__ T* data(__gm__ int64_t* args, int slot) {
    auto tensor = reinterpret_cast<__gm__ Tensor*>(args[slot]);
    return reinterpret_cast<__gm__ T*>(tensor->buffer.addr) + tensor->start_offset;
}

__aicore__ inline int32_t read_scalar_i32(__gm__ int32_t* address) {
    dcci(address, cache_line_t::SINGLE_CACHE_LINE);
    return *address;
}

// Rows are routed to the SHORT_SEQ/LONG_SEQ variant by the tier's split point, exactly as
// upstream's per-row dispatch does; the tier itself is chosen at run time from `topk`.
template <uint32_t MAX_TOPK_>
__aicore__ inline void run_tier(__gm__ int64_t* args) {
    using namespace topk_select_ascend;
    auto scores_tensor = reinterpret_cast<__gm__ Tensor*>(args[0]);
    auto pool = reinterpret_cast<__gm__ Tensor*>(args[2]);
    const bool decode = MAX_TOPK_ == 512 && pool->ndims == 2;
    const int output_slot = decode ? 4 : 3;
    auto output_tensor = reinterpret_cast<__gm__ Tensor*>(args[output_slot]);
    auto scores = data<bfloat16_t>(args, 0);
    auto lengths = data<int32_t>(args, 1);
    auto output = data<int32_t>(args, output_slot);
    auto output_offsets = data<int32_t>(args, 2);
    const uint32_t topk = decode ? decode_index::kIndexWidth : static_cast<uint32_t>(args[4]);
    const int64_t active = static_cast<int64_t>(args[5]);
    const bool use_offset = !decode && args[6] != 0;
    const int64_t score_stride = scores_tensor->strides[0];
    const int64_t output_stride = output_tensor->strides[0];
    const uint32_t vocab_size = static_cast<uint32_t>(scores_tensor->shapes[1]);
    const int64_t workers = get_block_num(args);
    const uint64_t saved_ctrl = get_ctrl();
    for (int64_t row = get_block_idx(args); row < active; row += workers) {
        RowArgs row_args;
        const int32_t raw_length = read_scalar_i32(lengths + row);
        // Upstream clamps an out-of-range row length to the input width.
        row_args.valid_len = raw_length < 0 ? 0
            : (static_cast<uint32_t>(raw_length) < vocab_size ? static_cast<uint32_t>(raw_length)
                                                              : vocab_size);
        row_args.row_in = scores + row * score_stride;
        row_args.row_out_value = nullptr;
        row_args.row_out_index = output + row * output_stride;
        row_args.output_idx_offset = use_offset ? read_scalar_i32(output_offsets + row) : 0;
        row_args.topk = topk;
        row_args.return_value = false;
        row_args.abort_when_nan_found = true;
        row_args.idx_oob_fill = -1;
        row_args.value_oob_fill_bits = 0xFC00u;  // bf16 -inf; unused while return_value is false
        row_args.pool = nullptr;
        if (decode) {
            row_args.pool = output_offsets + row * pool->strides[0];
            row_args.pages = data<int32_t>(args, 3) + row * args[7];
            row_args.page_rows = args[6];
            row_args.capacity = pool->shapes[1] < decode_index::kPoolBlocks ? pool->shapes[1] : decode_index::kPoolBlocks;
            row_args.width = args[8] < decode_index::kMaxPages ? args[8] : decode_index::kMaxPages;
        }
        AscendC::InitSocState();
        if constexpr (MAX_TOPK_ <= 512) {
            if (decode && try_resident_decode(row_args)) {
                asc_sync();
                continue;
            }
            if (row_args.valid_len <= SHORT_LONG_SEQ_SPLIT_POINT_512)
                Kernel<MAX_TOPK_, true, ALGO_512_SHORT_SEQ>::run(row_args);
            else
                Kernel<MAX_TOPK_, true, ALGO_512_LONG_SEQ>::run(row_args);
        } else if constexpr (MAX_TOPK_ <= 1024) {
            if (row_args.valid_len <= SHORT_LONG_SEQ_SPLIT_POINT_1024)
                Kernel<MAX_TOPK_, true, ALGO_1024_SHORT_SEQ>::run(row_args);
            else
                Kernel<MAX_TOPK_, true, ALGO_1024_LONG_SEQ>::run(row_args);
        } else {
            if (row_args.valid_len <= SHORT_LONG_SEQ_SPLIT_POINT_4096)
                Kernel<MAX_TOPK_, true, ALGO_4096_SHORT_SEQ>::run(row_args);
            else
                Kernel<MAX_TOPK_, true, ALGO_4096_LONG_SEQ>::run(row_args);
        }
        asc_sync();
    }
    set_ctrl(saved_ctrl);
}
}  // namespace


// Tier runners: the runtime `topk` fan-out over the compile-time tiers instantiated above.
namespace {
__aicore__ void run_tier_512(__gm__ int64_t* args) { run_tier<512>(args); }
__aicore__ void run_tier_1024(__gm__ int64_t* args) { run_tier<1024>(args); }
__aicore__ void run_tier_4096(__gm__ int64_t* args) { run_tier<4096>(args); }
}  // namespace
#endif

// DeepInfer candidate block maxima, lengths and restoration.
#if defined(INDEXER_CANDIDATES)
namespace {
using namespace deep_gemm;

constexpr uint32_t kBlockSize = 8;
constexpr uint32_t kBlockSizeBits = 3;
constexpr uint32_t kMaxTokens = 16384;
constexpr uint32_t kMaxBlocks = 2048;
constexpr uint32_t kIndexWidth = 512;

template <typename T>
__aicore__ inline __gm__ T* data(__gm__ int64_t* args, int slot) {
    auto tensor = reinterpret_cast<__gm__ Tensor*>(args[slot]);
    return reinterpret_cast<__gm__ T*>(tensor->buffer.addr) + tensor->start_offset;
}

// Adjacent rows belong to different AIVs. Publish only the four bytes owned
// by this worker; scalar GM stores can write back a stale shared cache line.
__aicore__ inline void publish_count(__gm__ int32_t* dst, int32_t value) {
    __ubuf__ int32_t count[64];
    fill_count(count, value);
    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ub_to_gm(dst, count, 1, 1, 0);
    asc_sync_notify(PIPE_MTE3, PIPE_V, EVENT_ID0);
    asc_sync_wait(PIPE_MTE3, PIPE_V, EVENT_ID0);
}

// Reduce BF16 scores in groups of eight and force the newest valid block into TopK.
__aicore__ inline __attribute__((always_inline)) void candidate_block_max(__gm__ int64_t* args) {
    const uint32_t block_size = static_cast<uint32_t>(args[4]);
    const uint32_t active = static_cast<uint32_t>(args[5]);
    if (block_size != kBlockSize)
        return;
    auto scores = reinterpret_cast<__gm__ Tensor*>(args[0]);
    auto output = reinterpret_cast<__gm__ Tensor*>(args[2]);
    const uint32_t max_len = static_cast<uint32_t>(scores->shapes[1]);
    const uint32_t workers = get_block_num(args);
    __ubuf__ bfloat16_t logits[kMaxTokens];
    __ubuf__ float maxima[kMaxBlocks];
    __ubuf__ bfloat16_t packed[kMaxBlocks];
    for (uint32_t row = get_block_idx(args); row < active; row += workers) {
        const uint32_t raw_len = data<uint32_t>(args, 1)[row];
        const uint32_t valid_len = raw_len < max_len ? raw_len : max_len;
        publish_count(data<int32_t>(args, 3) + row, (valid_len + kBlockSize - 1) >> kBlockSizeBits);
        const uint32_t last_block = valid_len == 0 ? 0 : (valid_len - 1) >> kBlockSizeBits;
        for (uint32_t token_begin = 0; token_begin < valid_len; token_begin += kMaxTokens) {
            const uint32_t tokens = valid_len - token_begin < kMaxTokens ? valid_len - token_begin : kMaxTokens;
            const uint32_t block_begin = token_begin >> kBlockSizeBits;
            copy_gm_to_ub(logits, data<bfloat16_t>(args, 0) + row * scores->strides[0] + token_begin,
                          1, tokens, 0);
            asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
            asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
            block_max_8(packed, logits, maxima, tokens, block_begin, last_block);
            asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
            asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
            copy_ub_to_gm(data<bfloat16_t>(args, 2) + row * output->strides[0] + block_begin,
                          packed, 1, (tokens + kBlockSize - 1) >> kBlockSizeBits, 0);
            // The next chunk reuses both the logits and packed output buffers.
            asc_sync();
        }
    }
}

// DeepInfer pools are sorted, unique prefixes followed by -1. Only the last
// visible block can be partial; find its rank without scanning the padded row.
__aicore__ inline void candidate_compact_lens(__gm__ int64_t* args) {
    auto candidates = reinterpret_cast<__gm__ Tensor*>(args[0]);
    const uint32_t active = static_cast<uint32_t>(args[4]);
    const int32_t block_size = static_cast<int32_t>(args[3]);
    const uint32_t workers = get_block_num(args);
    for (uint32_t row = get_block_idx(args); row < active; row += workers) {
        auto blocks = data<int32_t>(args, 0) + row * candidates->strides[0];
        const int32_t length = data<int32_t>(args, 1)[row];
        int32_t lo = 0, hi = candidates->shapes[1];
        while (lo < hi) {
            const int32_t mid = lo + (hi - lo) / 2;
            const int32_t id = blocks[mid];
            if (id >= 0 && id * block_size < length)
                lo = mid + 1;
            else
                hi = mid;
        }
        int32_t count = lo * block_size;
        if (lo > 0) {
            const int32_t remaining = length - blocks[lo - 1] * block_size;
            if (remaining < block_size)
                count -= block_size - remaining;
        }
        publish_count(data<int32_t>(args, 2) + row, count);
    }
}

// Map compact indices through the candidate pool and add the optional gathered KV base.
__aicore__ inline __attribute__((always_inline)) void restore_candidate_indices(__gm__ int64_t* args) {
    auto indices_tensor = reinterpret_cast<__gm__ Tensor*>(args[0]);
    auto restored_tensor = reinterpret_cast<__gm__ Tensor*>(args[3]);
    auto candidates = reinterpret_cast<__gm__ Tensor*>(args[1]);
    const uint32_t active = static_cast<uint32_t>(args[6]);
    const uint32_t block_size = static_cast<uint32_t>(args[5]);
    const bool has_offset = args[4] != 0;
    const uint32_t workers = get_block_num(args);
    __ubuf__ int32_t indices[kIndexWidth];
    __ubuf__ int32_t blocks[kMaxBlocks];
    for (uint32_t row = get_block_idx(args); row < active; row += workers) {
        const uint32_t capacity = candidates->shapes[1];
        const uint32_t width = indices_tensor->shapes[1] < kIndexWidth ? indices_tensor->shapes[1] : kIndexWidth;
        copy_gm_to_ub(indices, data<int32_t>(args, 0) + row * indices_tensor->strides[0], 1, width, 0);
        copy_gm_to_ub(blocks, data<int32_t>(args, 1) + row * candidates->strides[0], 1, capacity, 0);
        asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID0);
        asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);
        const int32_t offset = has_offset ? data<int32_t>(args, 2)[row] : 0;
        const int32_t signed_block_size = static_cast<int32_t>(block_size);
        const int32_t signed_capacity = static_cast<int32_t>(capacity);
        for (uint32_t i = 0; i < width; ++i) {
            const int32_t compact = indices[i];
            if (compact >= 0 && compact < indexer_metadata::block_token_offset(signed_capacity, signed_block_size)) {
                const int32_t block = indexer_metadata::token_block(compact, signed_block_size);
                const int32_t candidate = blocks[block];
                indices[i] = candidate < 0 ? -1
                    : indexer_metadata::block_token_offset(candidate, signed_block_size) + compact % signed_block_size + offset;
            } else {
                indices[i] = -1;
            }
        }
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
        copy_ub_to_gm(data<int32_t>(args, 3) + row * restored_tensor->strides[0], indices, 1, width, 0);
        // The next row's load reuses indices while this store is in flight.
        if (row + workers < active) {
            asc_sync_notify(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            asc_sync_wait(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        }
    }
}

// Translate request-relative blocks for sparse prefill. The scorer applies the residual ks % block_size.
__aicore__ inline __attribute__((always_inline)) void add_candidate_block_base(__gm__ int64_t* args) {
    auto candidates = reinterpret_cast<__gm__ Tensor*>(args[0]);
    auto output = reinterpret_cast<__gm__ Tensor*>(args[2]);
    const uint32_t active = static_cast<uint32_t>(args[4]);
    const int32_t block_size = static_cast<int32_t>(args[3]);
    const uint32_t workers = get_block_num(args);
    __ubuf__ int32_t blocks[kMaxBlocks];
    __ubuf__ int32_t base[1];
    for (uint32_t row = get_block_idx(args); row < active; row += workers) {
        const uint32_t capacity = candidates->shapes[1];
        copy_gm_to_ub(blocks, data<int32_t>(args, 0) + row * candidates->strides[0], 1, capacity, 0);
        copy_gm_to_ub(base, data<int32_t>(args, 1) + row, 1, 1, 0);
        asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID0);
        asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);
        const int32_t offset = indexer_metadata::token_block(base[0], block_size);
        for (uint32_t i = 0; i < capacity; ++i)
            blocks[i] = blocks[i] < 0 ? -1 : blocks[i] + offset;
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
        copy_ub_to_gm(data<int32_t>(args, 2) + row * output->strides[0], blocks, 1, capacity, 0);
        // Retire the store before the next load overwrites blocks.
        if (row + workers < active) {
            asc_sync_notify(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            asc_sync_wait(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        }
    }
}

// If the entire gathered KV fits TopK, every visible block is in the sorted pool.
// DeepSelect returns the compact positions in order and pads the rest with -1.
__simt_vf__ __launch_bounds__(256) inline void map_short_row(
    __gm__ int32_t* pool, __gm__ int32_t* output, int32_t length, int32_t start
) {
    for (uint32_t i = threadIdx.x; i < kIndexWidth; i += 256) {
        int32_t index = -1;
        if (static_cast<int32_t>(i) < length) {
            const int32_t block = pool[i / kBlockSize];
            if (block >= 0)
                index = start + block * kBlockSize + i % kBlockSize;
        }
        output[i] = index;
    }
    asc_threadfence();
}

__aicore__ inline void map_short_prefill(__gm__ int64_t* args) {
    auto pool = reinterpret_cast<__gm__ Tensor*>(args[1]);
    auto output = reinterpret_cast<__gm__ Tensor*>(args[3]);
    asc_init();
    for (uint32_t row = get_block_idx(args); row < args[4]; row += get_block_num(args)) {
        cce::async_invoke<map_short_row>(
            cce::dim3(256), data<int32_t>(args, 1) + row * pool->strides[0],
            data<int32_t>(args, 3) + row * output->strides[0], data<int32_t>(args, 0)[row], data<int32_t>(args, 2)[row]);
    }
    asc_sync_pipe(PIPE_ALL);
}

}  // namespace

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
    // Prefill reuses the same GM addresses across chunks and dispatches. Refresh
    // scalar reads of lengths, candidate IDs and offsets once per task, before
    // deriving the valid prefix that DeepSelect will read from sparse logits.
    dcci(reinterpret_cast<__gm__ void*>(args), cache_line_t::ENTIRE_DATA_CACHE);
    // Short prefill starts with a length vector. The reduction consumes BF16 logits;
    // restoration takes two matrices. The other operations map a block matrix.
    const auto* input = reinterpret_cast<__gm__ Tensor*>(args[0]);
    const auto* second = reinterpret_cast<__gm__ Tensor*>(args[1]);
    const auto* third = reinterpret_cast<__gm__ Tensor*>(args[2]);
    if (input->ndims == 1)
        map_short_prefill(args);
    else if (input->dtype == DataType::BFLOAT16)
        candidate_block_max(args);
    else if (second->ndims == 2)
        restore_candidate_indices(args);
    else if (third->ndims == 1)
        candidate_compact_lens(args);
    else
        add_candidate_block_base(args);
}
#endif

// Map logical KV indices to physical page slots; preserve padding.
#if defined(INDEXER_MAP)
namespace {
using namespace deep_gemm;

using namespace decode_index;

template <typename T>
__aicore__ inline __gm__ T* data(__gm__ int64_t* args, int slot) {
    auto tensor = reinterpret_cast<__gm__ Tensor*>(args[slot]);
    return reinterpret_cast<__gm__ T*>(tensor->buffer.addr) + tensor->start_offset;
}

// Dense conversion consumes logical TopK. Sparse Decode converts in DeepSelect.
__aicore__ inline void convert_decode(__gm__ int64_t* args) {
    auto indices = reinterpret_cast<__gm__ Tensor*>(args[0]);
    auto output = reinterpret_cast<__gm__ Tensor*>(args[3]);
    const uint32_t page_rows = args[4];
    const uint64_t table_stride = args[5];
    const uint64_t table_width = table_stride;
    const uint32_t width = table_width < kMaxPages ? table_width : kMaxPages;
    const uint32_t active = args[6];
    const uint32_t topk = indices->shapes[1] < kIndexWidth ? indices->shapes[1] : kIndexWidth;
    __ubuf__ int32_t selected[kIndexWidth], pages[kMaxPages], result[kIndexWidth];
    for (uint32_t row = get_block_idx(args); row < active; row += get_block_num(args)) {
        const int32_t length = data<int32_t>(args, 1)[row];
        copy_gm_to_ub(selected, data<int32_t>(args, 0) + row * indices->strides[0], 1, topk, 0);
        copy_gm_to_ub(pages, data<int32_t>(args, 2) + row * table_stride, 1, width, 0);
        asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
        asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
        const int32_t limit = length < static_cast<int32_t>(topk) ? length : static_cast<int32_t>(topk);
        if (page_rows == 128)
            map_decode_row<7, false>(selected, nullptr, pages, result, limit, 0, width);
        else
            map_decode_row<6, false>(selected, nullptr, pages, result, limit, 0, width);
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
        copy_ub_to_gm(data<int32_t>(args, 3) + row * output->strides[0], result, 1, topk, 0);
        asc_sync_pipe(PIPE_ALL);
    }
}

}  // namespace

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
    convert_decode(args);
}
#endif

// Gather Prefill data and scales from fused index-cache pages.
#if defined(INDEXER_GATHER)
namespace {
template <typename T>
__aicore__ inline __gm__ T* data(__gm__ int64_t* args, int slot) {
    auto tensor = reinterpret_cast<__gm__ Tensor*>(args[slot]);
    return reinterpret_cast<__gm__ T*>(tensor->buffer.addr) + tensor->start_offset;
}
}
// Gather the page's FP4 payload and four UE8M0 bytes directly into the scorer's layout.
extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
    auto main_slots = data<int32_t>(args, 0);
    auto fused_cache = data<uint8_t>(args, 1);
    auto out_kv = data<uint32_t>(args, 2);
    auto sf = reinterpret_cast<__gm__ Tensor*>(args[3]);
    auto out_sf = data<uint8_t>(args, 3);
    const uint32_t total_k = static_cast<uint32_t>(args[4]);
    const uint32_t page_rows = static_cast<uint32_t>(args[5]);
    const uint64_t page_stride = static_cast<uint64_t>(page_rows) * 68;
    const uint32_t worker = get_block_idx(args), workers = get_block_num(args);

    for (uint32_t row = worker; row < total_k; row += workers) {
        const int32_t slot = main_slots[row];
        uint32_t sf_word = 0;
        if (slot < 0) {
            for (uint32_t word = 0; word < 16; ++word)
                out_kv[row * 16 + word] = 0;
        } else {
            const auto block = indexer_metadata::page_of(slot, static_cast<int32_t>(page_rows));
            const auto src_row = indexer_metadata::row_in_page(slot, static_cast<int32_t>(page_rows));
            auto page = reinterpret_cast<__gm__ uint32_t*>(fused_cache + block * page_stride);
            for (uint32_t word = 0; word < 16; ++word)
                out_kv[row * 16 + word] = page[src_row * 16 + word];
            sf_word = page[page_rows * 16 + src_row];
        }
        for (uint32_t pair = 0; pair < 2; ++pair) {
            const auto offset = indexer_metadata::scale_pair_byte_offset(sf, row, pair, total_k);
            *reinterpret_cast<__gm__ uint16_t*>(out_sf + offset) = static_cast<uint16_t>(sf_word >> (16 * pair));
        }
    }
}
#endif

#if !defined(INDEXER_PROJECTION) && !defined(INDEXER_METADATA) && !defined(INDEXER_SCORE) && \
    !defined(INDEXER_SELECT) && !defined(INDEXER_CANDIDATES) && !defined(INDEXER_MAP) && !defined(INDEXER_GATHER)
#error "Select a Lightning Indexer entry when compiling this source."
#endif
