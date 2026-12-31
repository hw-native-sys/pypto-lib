/*
Adapted from DeepGEMM-Ascend mega_mhc (fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7).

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
#include <utility>
#include <c_api/asc_simd.h>
#include <c_api/cache_ctrl/cache_ctrl.h>
#include <utils/debug/asc_assert.h>
#include <c_api/cube_compute/cube_compute.h>
#include <pto/pto-inst.hpp>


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

#if defined(MHC_PREFILL_REUSE) || defined(MHC_PREFILL_GATE)
namespace prefill_reuse {
constexpr unsigned kPrefixReady = 11;
// Split only at a complete wave of 32 AIVs x 16 rows per transform.
// The first part must cover at least one full M256 x N224 projection wave.
__aicore__ inline unsigned prefix_rows(unsigned rows, unsigned workers) {
    constexpr unsigned wave = 32 * 16;
    return workers == 32 && rows >= 4 * wave ? rows / (2 * wave) * wave : 0;
}
}  // namespace prefill_reuse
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

namespace deep_gemm::layout::mega_mhc {

// Model geometry
constexpr uint32_t kNumRoutes = 4;
constexpr uint32_t kNumHCOutputs = kNumRoutes * (kNumRoutes + 2);
constexpr uint32_t kNumFP32toBF16Splits = 3;

// Main block dimensions
constexpr uint32_t kNumSubAIVs = 2;
constexpr uint32_t BLOCK_M = 32;
constexpr uint32_t BLOCK_N = 32;
constexpr uint32_t BLOCK_K = 512;
constexpr uint32_t MAD_K = 64;
constexpr uint32_t SUB_BLOCK_M = BLOCK_M / kNumSubAIVs;
constexpr uint32_t BLOCK_H = BLOCK_K / kNumRoutes;
constexpr uint32_t kNumKSplits = 8;

// Split-K partitions
static_assert(kNumKSplits > 0 && kNumAICores >= kNumKSplits && kNumAICores % kNumKSplits == 0);
// Fixed Prenorm L0C residency budget per AIC, independent of the M block size.
constexpr uint32_t kNumPrenormL0CBytes = 32 * 1024;
constexpr uint32_t kNumTokensPerAIC = kNumPrenormL0CBytes / (BLOCK_N * sizeof(float));
constexpr uint32_t kNumChunkStages = 2;
constexpr uint32_t kFFTSChunkFlagOffset = 0;

#ifdef MHC_REPLAY
// Index by source M32 so Cube, both AIVs and the independently scheduled epilogues
// agree on which tiles to project. A typical request contributes one contiguous
// suffix. Disjoint runs in one tile, duplicates and holes retain gather semantics.
struct ReplayPlan {
    static constexpr uint32_t kMaxRows = MHC_REPLAY_ROWS;
    static_assert(kMaxRows <= 65536);  // Span destinations are zero-based uint16_t indices.
    static constexpr uint32_t kScattered = BLOCK_M + 1;
    struct Span {
        uint16_t destination;
        uint8_t first;
        uint8_t end;
    };
    Span spans[ceil_div(kMaxRows, BLOCK_M)];
    __gm__ int32_t* indices;
    uint32_t count;
    uint32_t rows;
    gm_ptr<bfloat16_t> query{0, 0};

    __aicore__ inline void build() {
        for (uint32_t i = 0; i < ceil_div(rows, BLOCK_M); ++i)
            spans[i] = {0, 0, 0};
        for (uint32_t dst = 0; dst < count; ) {
            const uint32_t source = indices[dst];
            if (source >= rows) {
                ++dst;
                continue;
            }
            const uint32_t offset = source % BLOCK_M;
            const uint32_t limit = min(count - dst, min(rows - source, BLOCK_M - offset));
            uint32_t length = 1;
            while (length < limit && static_cast<uint32_t>(indices[dst + length]) == source + length)
                ++length;
            auto& span = spans[source / BLOCK_M];
            if (span.end == 0)
                span = {uint16_t(dst), uint8_t(offset), uint8_t(offset + length)};
            else
                span.end = kScattered;
            dst += length;
        }
    }

    __aicore__ inline bool needs(uint32_t row, uint32_t length) const {
        const auto span = spans[row / BLOCK_M];
        const uint32_t offset = row % BLOCK_M;
        return span.end > BLOCK_M || (span.end > offset && span.first < offset + length);
    }

    // Every producer tile lies entirely inside one M32. The callback receives a
    // UB row offset, a compact GM destination and the number of adjacent rows.
    template <typename Store>
    __aicore__ inline void emit(uint32_t row, uint32_t length, Store store) const {
        const auto span = spans[row / BLOCK_M];
        if (span.end == 0)
            return;
        if (span.end > BLOCK_M) {
            for (uint32_t dst = 0; dst < count; ++dst) {
                const uint32_t offset = uint32_t(indices[dst]) - row;
                if (offset < length)
                    store(offset, dst, 1);
            }
            return;
        }
        const uint32_t offset = row % BLOCK_M;
        const uint32_t first = offset > span.first ? offset : span.first;
        const uint32_t end = min(offset + length, uint32_t(span.end));
        if (first < end)
            store(first - offset, span.destination + first - span.first, end - first);
    }
};
#endif

// Host/device argument packs for the Mix and Norm/Quant consumers
struct MixArgs {
    gm_ptr<float> scales;
    gm_ptr<float> bases;
    gm_ptr<float> new_prev_mix;
    gm_ptr<float> new_post_mix;
    gm_ptr<float> new_comb_res_mix;
    float hc_norm_eps;
    float hc_pre_eps;
    float hc_post_scale;
    float sinkhorn_eps;
    uint32_t num_sinkhorn_iters;
};

struct NormArgs {
    // Host storage types have the same ABI as the device BF16/FP8 types
#ifdef __CCE__
    using bf16_t = bfloat16_t;
    using fp8_t = float8_e4m3_t;
#else
    using bf16_t = uint16_t;
    using fp8_t = uint8_t;
#endif

    uint32_t shape_m;
    gm_ptr<bf16_t> weight;
    gm_ptr<bf16_t> new_residual;
    float eps;
    float scale;
    gm_ptr<bf16_t> y_bf16;
    gm_ptr<fp8_t> y_fp8;
    // SF packs two UE8M0 scales per uint16_t; stride is the non-contiguous dimension's stride in elements
    gm_ptr<uint16_t> y_sf;
    uint32_t y_sf_stride;
};

struct KernelArgs {
    // Pack all AIC inputs (residual, fn, workspace, norm_args.shape_m) into Line 0 (0..59B).
    gm_ptr<NormArgs::bf16_t> gm_residual;
    gm_ptr<float> gm_fn;
    __gm__ float* workspace;
    NormArgs norm_args;
    gm_ptr<NormArgs::bf16_t> gm_layer_input;
    gm_ptr<float> gm_shifted_prev_mix, gm_post_mix, gm_comb_res_mix;
    MixArgs mix_args;
#ifdef MHC_REPLAY
    const ReplayPlan* replay;
#endif
};

// Workspace offsets and lengths are in FP32 elements
struct WorkspaceBuffer {
    uint64_t offset;
    uint64_t num_elements;

    constexpr __aicore__ __gm__ float* get_ptr(__gm__ float* base) const {
        return base + offset;
    }
};

constexpr uint32_t kWorkspaceBlockM = 64;

// Prenorm/HC workspace M order is [M block, K split, row within block]
template <uint32_t kNumKSplits, uint32_t BLOCK_M = 1>
constexpr __aicore__ uint64_t get_workspace_m_idx(uint32_t m_idx, uint32_t k_split_idx = 0) {
    static_assert(BLOCK_M > 0 && kWorkspaceBlockM % BLOCK_M == 0);
    return (uint64_t(m_idx / kWorkspaceBlockM) * kNumKSplits + k_split_idx) * kWorkspaceBlockM + m_idx % kWorkspaceBlockM;
}

template <uint32_t SHAPE_N>
constexpr __aicore__ uint32_t get_prenorm_split_stride_bytes() {
    return kWorkspaceBlockM * SHAPE_N * sizeof(float);
}

constexpr __aicore__ uint32_t get_sqr_sum_split_stride_bytes() {
    return kWorkspaceBlockM * sizeof(float);
}

// Prenorm [ceil(M/64), splits, 64, N], then HC [ceil(M/64), splits, 64]
// RMS reserves the same capacity as HC, packed into smaller M groups by the kernel
template <uint32_t SHAPE_N, uint32_t kNumKSplits>
struct MegaHCWorkspaceLayout {
    const uint64_t num_rows;
    const WorkspaceBuffer prenorm{0, num_rows * SHAPE_N};
    const WorkspaceBuffer hc_sqr_sum{prenorm.offset + prenorm.num_elements, num_rows};
    const WorkspaceBuffer rms_sqr_sum{hc_sqr_sum.offset + hc_sqr_sum.num_elements, num_rows};
    const uint64_t num_bytes = (rms_sqr_sum.offset + rms_sqr_sum.num_elements) * sizeof(float);

    constexpr __aicore__ explicit MegaHCWorkspaceLayout(uint32_t shape_m)
        : num_rows(((uint64_t(shape_m) + kWorkspaceBlockM - 1) / kWorkspaceBlockM) * kNumKSplits * kWorkspaceBlockM) {}
};

} // namespace deep_gemm::layout::mega_mhc


// Device primitives, split by abstraction layer:
//   tile_ptr — operand_ptr / result_ptr (shape-carrying device pointers) + l*_ptr aliases
//   copy     — GM/L1/L0/UB data movement, scale-factor load, mad, quant-mode inference
//   sync     — intra-block / flag / ffts synchronization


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

namespace deep_gemm::mega_mhc {

// Reduce K-split partials in ascending split order into split 0
template <uint32_t kNumKSplits, uint32_t kNumElements>
__simd_vf__ inline void vf_reduce_splits(__ubuf__ float* partials) {
    constexpr uint32_t VL_b32 = sizeof(vector_float) / sizeof(float);

    static_assert(kNumElements < VL_b32 || kNumElements % VL_b32 == 0);
    vector_bool mask_b32;
    if constexpr (kNumElements < VL_b32) {
        uint32_t num_elements = kNumElements;
        mask_b32 = asc_update_mask_b32(num_elements);
    } else {
        mask_b32 = asc_create_mask_b32(PAT_ALL);
    }

    for (uint32_t offset = 0; offset < kNumElements; offset += VL_b32) {
        vector_float sum, partial;
        asc_loadalign(sum, partials + offset);

        for (uint32_t split_idx = 1; split_idx < kNumKSplits; ++ split_idx) {
            asc_loadalign(partial, partials + split_idx * kNumElements + offset);
            asc_add(sum, sum, partial, mask_b32);
        }

        asc_storealign(partials + offset, sum, mask_b32);
    }
}

// Broadcast each four-lane row or column sum with two butterfly gathers
__simd_callee__ inline void mix_axis_sum(vector_float& dst, vector_float src,
                                         vector_uint32_t first_swap_idx, vector_uint32_t second_swap_idx, vector_bool mask_b32) {
    vector_float neighbor, pair_sum;
    asc_gather(neighbor, src, first_swap_idx);
    asc_add(pair_sum, src, neighbor, mask_b32);
    asc_gather(neighbor, pair_sum, second_swap_idx);
    asc_add(dst, pair_sum, neighbor, mask_b32);
}

template <uint32_t BLOCK_M, uint32_t kNumRoutes>
__simd_callee__ inline void mix_sinkhorn(__ubuf__ float* ub_comb_logits, __ubuf__ float* ub_comb,
                                         float sinkhorn_eps, uint32_t num_sinkhorn_iters) {
    constexpr uint32_t VL_b32 = sizeof(vector_float) / sizeof(float);

    static_assert(kNumRoutes == 4 and BLOCK_M * kNumRoutes * kNumRoutes % VL_b32 == 0);
    constexpr int32_t kNumDataBlockElements = kDataBlockBytes / sizeof(float);
    const vector_bool mask_b32 = asc_create_mask_b32(PAT_ALL);

    vector_int32_t lane_idx, index_mask;
    vector_int32_t datablock_lane_idx, m_datablock_offset;
    vector_int32_t comb_lane_idx, row_max_idx;
    asc_arange(lane_idx, 0);

    // Lane 16*t + 4*r + c holds token t, row r, column c of a row-major 4x4 matrix
    // Each eight-lane datablock spans two rows; low/high masks select even/odd rows
    asc_duplicate_scalar(index_mask, kNumDataBlockElements - 1, mask_b32);
    asc_and(datablock_lane_idx, lane_idx, index_mask, mask_b32);
    vector_bool row_mask_b32_low, row_mask_b32_high;
    asc_lt_scalar(row_mask_b32_low, datablock_lane_idx, int32_t(kNumRoutes), mask_b32);
    asc_ge_scalar(row_mask_b32_high, datablock_lane_idx, int32_t(kNumRoutes), mask_b32);

    // row_max_idx = (lane / 16) * 2 + (lane % 16) / 8: broadcast one packed result per datablock
    asc_shiftright_scalar(m_datablock_offset, lane_idx, 4, mask_b32);
    asc_shiftleft_scalar(m_datablock_offset, m_datablock_offset, 1, mask_b32);
    asc_duplicate_scalar(index_mask, int32_t(kNumRoutes * kNumRoutes - 1), mask_b32);
    asc_and(comb_lane_idx, lane_idx, index_mask, mask_b32);
    asc_shiftright_scalar(row_max_idx, comb_lane_idx, 3, mask_b32);
    asc_add(row_max_idx, m_datablock_offset, row_max_idx, mask_b32);

    // Row gathers use lane ^ {1, 2} to swap columns; column gathers use lane ^ {4, 8} to swap rows
    vector_int32_t row_swap1;
    asc_duplicate_scalar(index_mask, 1, mask_b32);
    asc_xor(row_swap1, lane_idx, index_mask, mask_b32);
    auto row_swap1_idx = reinterpret_cast<vector_uint32_t&>(row_swap1);
    vector_int32_t row_swap2;
    asc_duplicate_scalar(index_mask, 2, mask_b32);
    asc_xor(row_swap2, lane_idx, index_mask, mask_b32);
    auto row_swap2_idx = reinterpret_cast<vector_uint32_t&>(row_swap2);

    vector_int32_t col_swap1;
    asc_duplicate_scalar(index_mask, int32_t(kNumRoutes), mask_b32);
    asc_xor(col_swap1, lane_idx, index_mask, mask_b32);
    auto col_swap1_idx = reinterpret_cast<vector_uint32_t&>(col_swap1);
    vector_int32_t col_swap2;
    asc_duplicate_scalar(index_mask, int32_t(2 * kNumRoutes), mask_b32);
    asc_xor(col_swap2, lane_idx, index_mask, mask_b32);
    auto col_swap2_idx = reinterpret_cast<vector_uint32_t&>(col_swap2);
    auto row_max_broadcast_idx = reinterpret_cast<vector_uint32_t&>(row_max_idx);

    // Load combination logits
    constexpr uint32_t kNumVectors = BLOCK_M * kNumRoutes * kNumRoutes / VL_b32;
    vector_float comb_values[kNumVectors];
    vector_float reduced_values[kNumVectors];
    #pragma unroll
    for (uint32_t vector_idx = 0; vector_idx < kNumVectors; ++ vector_idx)
        asc_loadalign(comb_values[vector_idx], ub_comb_logits + vector_idx * VL_b32);

    // row_max_low[0..7] = [t0_r0, t0_r2, t1_r0, t1_r2, ...]
    // row_max_high[0..7] = [t0_r1, t0_r3, t1_r1, t1_r3, ...]
    // Gather broadcasts both maxima over eight lanes; select assigns each row's four lanes its maximum
    #pragma unroll
    for (uint32_t vector_idx = 0; vector_idx < kNumVectors; ++ vector_idx) {
        vector_float row_max_low, row_max_high;
        vector_uint32_t row_max_broadcast_low, row_max_broadcast_high;
        asc_reduce_max_datablock(row_max_low, comb_values[vector_idx], row_mask_b32_low);
        asc_gather(row_max_broadcast_low, reinterpret_cast<vector_uint32_t&>(row_max_low), row_max_broadcast_idx);
        asc_reduce_max_datablock(row_max_high, comb_values[vector_idx], row_mask_b32_high);
        asc_gather(row_max_broadcast_high, reinterpret_cast<vector_uint32_t&>(row_max_high), row_max_broadcast_idx);
        asc_select(reduced_values[vector_idx], reinterpret_cast<vector_float&>(row_max_broadcast_low),
                   reinterpret_cast<vector_float&>(row_max_broadcast_high), row_mask_b32_low);
    }

    // Exponentiate logits after subtracting each row maximum
    #pragma unroll
    for (uint32_t vector_idx = 0; vector_idx < kNumVectors; ++ vector_idx)
        asc_exp_sub(comb_values[vector_idx], comb_values[vector_idx], reduced_values[vector_idx], mask_b32);

    // First row normalization adds epsilon after division
    #pragma unroll
    for (uint32_t vector_idx = 0; vector_idx < kNumVectors; ++ vector_idx)
        mix_axis_sum(reduced_values[vector_idx], comb_values[vector_idx], row_swap1_idx, row_swap2_idx, mask_b32);

    #pragma unroll
    for (uint32_t vector_idx = 0; vector_idx < kNumVectors; ++ vector_idx) {
        asc_div(comb_values[vector_idx], comb_values[vector_idx], reduced_values[vector_idx], mask_b32);
        asc_add_scalar(comb_values[vector_idx], comb_values[vector_idx], sinkhorn_eps, mask_b32);
    }

    // First column normalization adds epsilon to the denominator
    #pragma unroll
    for (uint32_t vector_idx = 0; vector_idx < kNumVectors; ++ vector_idx)
        mix_axis_sum(reduced_values[vector_idx], comb_values[vector_idx], col_swap1_idx, col_swap2_idx, mask_b32);

    #pragma unroll
    for (uint32_t vector_idx = 0; vector_idx < kNumVectors; ++ vector_idx) {
        asc_add_scalar(reduced_values[vector_idx], reduced_values[vector_idx], sinkhorn_eps, mask_b32);
        asc_div(comb_values[vector_idx], comb_values[vector_idx], reduced_values[vector_idx], mask_b32);
    }

    // Repeat row and column normalization in the original FP32 accumulation order
    for (uint32_t iteration_idx = 1; iteration_idx < num_sinkhorn_iters; ++ iteration_idx) {
        // Normalize rows
        #pragma unroll
        for (uint32_t vector_idx = 0; vector_idx < kNumVectors; ++ vector_idx)
            mix_axis_sum(reduced_values[vector_idx], comb_values[vector_idx], row_swap1_idx, row_swap2_idx, mask_b32);

        #pragma unroll
        for (uint32_t vector_idx = 0; vector_idx < kNumVectors; ++ vector_idx) {
            asc_add_scalar(reduced_values[vector_idx], reduced_values[vector_idx], sinkhorn_eps, mask_b32);
            asc_div(comb_values[vector_idx], comb_values[vector_idx], reduced_values[vector_idx], mask_b32);
        }

        // Normalize columns
        #pragma unroll
        for (uint32_t vector_idx = 0; vector_idx < kNumVectors; ++ vector_idx)
            mix_axis_sum(reduced_values[vector_idx], comb_values[vector_idx], col_swap1_idx, col_swap2_idx, mask_b32);

        #pragma unroll
        for (uint32_t vector_idx = 0; vector_idx < kNumVectors; ++ vector_idx) {
            asc_add_scalar(reduced_values[vector_idx], reduced_values[vector_idx], sinkhorn_eps, mask_b32);
            asc_div(comb_values[vector_idx], comb_values[vector_idx], reduced_values[vector_idx], mask_b32);
        }
    }

    // Store combination coefficients
    #pragma unroll
    for (uint32_t vector_idx = 0; vector_idx < kNumVectors; ++ vector_idx)
        asc_storealign(ub_comb + vector_idx * VL_b32, comb_values[vector_idx], mask_b32);
}

// Apply HC normalization and the learned affine transform, preserving separate FP32 rounding
__simd_callee__ inline void mix_logits(vector_float& value, vector_float rms_scale,
                                       vector_float scale, vector_float base, vector_bool mask_b32) {
    asc_mul(value, value, rms_scale, mask_b32);
    asc_mul(value, value, scale, mask_b32);
    asc_add(value, value, base, mask_b32);
}

// Sigmoid: 1 / (1 + exp(-value))
__simd_callee__ inline void sigmoid(vector_float& value, vector_float zero,
                                    vector_float one, vector_bool mask_b32) {
    asc_exp_sub(value, zero, value, mask_b32);
    asc_add_scalar(value, value, 1.0f, mask_b32);
    asc_div(value, one, value, mask_b32);
}

// Normalize Prenorm sums, produce pre/post coefficients, and leave comb logits for Sinkhorn
template <uint32_t SHAPE_H, uint32_t SHAPE_N, uint32_t BLOCK_M, uint32_t kNumRoutes>
__simd_callee__ inline void pre_post_and_comb_logits(__ubuf__ float* ub_prenorm, __ubuf__ float* ub_hc_sqr_sum,
                                                     __ubuf__ float* ub_scales, __ubuf__ float* ub_bases,
                                                     __ubuf__ float* ub_pre, __ubuf__ float* ub_post,
                                                     __ubuf__ float* ub_comb_logits,
                                                     float hc_norm_eps, float hc_pre_eps, float hc_post_scale) {
    constexpr uint32_t VL_b32 = sizeof(vector_float) / sizeof(float);

    static_assert(kNumRoutes == 4 and BLOCK_M * kNumRoutes <= VL_b32);
    static_assert(SHAPE_N == 2 * kNumRoutes + kNumRoutes * kNumRoutes);

    const auto mask_b32 = asc_create_mask_b32(PAT_ALL);
    uint32_t actual_m = BLOCK_M;
    uint32_t num_coeffs = BLOCK_M * kNumRoutes;
    const auto m_mask_b32 = asc_update_mask_b32(actual_m);
    const auto coeff_mask_b32 = asc_update_mask_b32(num_coeffs);

    vector_float one, zero;
    vector_float inverse_hc_width;
    vector_float hc_rms_scale_all, bases_all;
    vector_int32_t lane_idx;
    vector_int32_t route_index_mask, comb_index_mask;
    vector_int32_t route_idx, comb_idx;
    asc_duplicate_scalar(one, 1.0f, mask_b32);
    asc_duplicate_scalar(zero, 0.0f, mask_b32);
    asc_duplicate_scalar(inverse_hc_width, 1.0f / float(kNumRoutes * SHAPE_H), mask_b32);

    // Compute one HC RMS scale per token
    asc_loadalign(hc_rms_scale_all, ub_hc_sqr_sum);
    asc_mul(hc_rms_scale_all, hc_rms_scale_all, inverse_hc_width, m_mask_b32);
    asc_add_scalar(hc_rms_scale_all, hc_rms_scale_all, hc_norm_eps, m_mask_b32);
    asc_sqrt(hc_rms_scale_all, hc_rms_scale_all, m_mask_b32);
    asc_div(hc_rms_scale_all, one, hc_rms_scale_all, m_mask_b32);

    // Prenorm rows and bases use [pre(4), post(4), row-major comb(16)]
    // route_idx = lane % 4; comb_idx = lane % 16
    asc_loadalign(bases_all, ub_bases);
    asc_arange(lane_idx, 0);
    asc_duplicate_scalar(route_index_mask, kNumRoutes - 1, mask_b32);
    asc_duplicate_scalar(comb_index_mask, kNumRoutes * kNumRoutes - 1, mask_b32);
    asc_and(route_idx, lane_idx, route_index_mask, mask_b32);
    asc_and(comb_idx, lane_idx, comb_index_mask, mask_b32);

    // Pre/post output lane = 4*t + r: pre_idx = 24*t + r, post_idx = pre_idx + 4
    // Gather RMS[t] for all four routes; bases repeat [0..3] and [4..7] per token
    vector_int32_t m_idx, prenorm_m_offset;
    vector_int32_t pre_idx, post_idx, post_base_idx;
    vector_float hc_rms_scale;
    vector_float pre_scale, post_scale;
    vector_float pre_base, post_base;
    vector_float pre_value, post_value;
    asc_shiftright_scalar(m_idx, lane_idx, __builtin_ctz(kNumRoutes), mask_b32);
    asc_mul_scalar(prenorm_m_offset, m_idx, int32_t(SHAPE_N), mask_b32);
    asc_add(pre_idx, prenorm_m_offset, route_idx, mask_b32);
    asc_add_scalar(post_idx, pre_idx, kNumRoutes, mask_b32);

    asc_gather(hc_rms_scale, hc_rms_scale_all, reinterpret_cast<vector_uint32_t&>(m_idx));
    asc_gather(pre_value, ub_prenorm, reinterpret_cast<vector_uint32_t&>(pre_idx), coeff_mask_b32);
    asc_gather(post_value, ub_prenorm, reinterpret_cast<vector_uint32_t&>(post_idx), coeff_mask_b32);
    asc_loadalign_brc_elem(pre_scale, ub_scales);
    asc_loadalign_brc_elem(post_scale, ub_scales + 1);
    asc_gather(pre_base, bases_all, reinterpret_cast<vector_uint32_t&>(route_idx));
    asc_add_scalar(post_base_idx, route_idx, kNumRoutes, mask_b32);
    asc_gather(post_base, bases_all, reinterpret_cast<vector_uint32_t&>(post_base_idx));

    mix_logits(pre_value, hc_rms_scale, pre_scale, pre_base, mask_b32);
    mix_logits(post_value, hc_rms_scale, post_scale, post_base, mask_b32);
    sigmoid(pre_value, zero, one, mask_b32);
    sigmoid(post_value, zero, one, mask_b32);
    asc_add_scalar(pre_value, pre_value, hc_pre_eps, mask_b32);
    asc_mul_scalar(post_value, post_value, hc_post_scale, mask_b32);

    asc_storealign(ub_pre, pre_value, coeff_mask_b32);
    asc_storealign(ub_post, post_value, coeff_mask_b32);
#ifdef MHC_REPLAY
    // Odd pre/post rows start 16 bytes into a DMA block. Keep a shifted view
    // in UB so all compact stores begin on a 32-byte boundary.
    vector_int32_t shifted;
    asc_add_scalar(shifted, lane_idx, int32_t(kNumRoutes), mask_b32);
    vector_int32_t lane_mask;
    asc_duplicate_scalar(lane_mask, BLOCK_M * kNumRoutes - 1, mask_b32);
    asc_and(shifted, shifted, lane_mask, mask_b32);
    vector_float odd;
    asc_gather(odd, pre_value, reinterpret_cast<vector_uint32_t&>(shifted));
    asc_storealign(ub_pre + BLOCK_M * kNumRoutes, odd, coeff_mask_b32);
    asc_gather(odd, post_value, reinterpret_cast<vector_uint32_t&>(shifted));
    asc_storealign(ub_post + BLOCK_M * kNumRoutes, odd, coeff_mask_b32);
#endif

    // Compute combination logits for Sinkhorn
    vector_int32_t comb_base_idx;
    vector_float comb_base, comb_scale;
    asc_add_scalar(comb_base_idx, comb_idx, 2 * kNumRoutes, mask_b32);
    asc_gather(comb_base, bases_all, reinterpret_cast<vector_uint32_t&>(comb_base_idx));
    asc_loadalign_brc_elem(comb_scale, ub_scales + 2);

    // Each vector holds four row-major 4x4 matrices: m = 4*vector_idx + lane/16
    // Gather prenorm[24*m + 8 + lane%16]; RMS[m] broadcasts across the token's 16 lanes
    #pragma unroll
    for (int32_t vector_idx = 0; vector_idx < BLOCK_M * kNumRoutes * kNumRoutes / VL_b32; ++ vector_idx) {
        vector_int32_t m_idx, prenorm_m_offset;
        vector_int32_t prenorm_idx;
        vector_float comb_value, hc_rms_scale;
        asc_shiftright_scalar(m_idx, lane_idx, __builtin_ctz(kNumRoutes * kNumRoutes), mask_b32);
        asc_add_scalar(m_idx, m_idx, vector_idx * (VL_b32 / (kNumRoutes * kNumRoutes)), mask_b32);
        asc_mul_scalar(prenorm_m_offset, m_idx, int32_t(SHAPE_N), mask_b32);
        asc_add_scalar(prenorm_idx, prenorm_m_offset, 2 * kNumRoutes, mask_b32);
        asc_add(prenorm_idx, prenorm_idx, comb_idx, mask_b32);

        asc_gather(comb_value, ub_prenorm, reinterpret_cast<vector_uint32_t&>(prenorm_idx), mask_b32);
        asc_gather(hc_rms_scale, hc_rms_scale_all, reinterpret_cast<vector_uint32_t&>(m_idx));

        mix_logits(comb_value, hc_rms_scale, comb_scale, comb_base, mask_b32);

        asc_storealign(ub_comb_logits + vector_idx * VL_b32, comb_value, mask_b32);
    }
}

template <uint32_t SHAPE_H, uint32_t SHAPE_N, uint32_t BLOCK_M, uint32_t kNumRoutes>
__simd_vf__ inline void vf_process_mix_coeff(__ubuf__ float* ub_prenorm, __ubuf__ float* ub_hc_sqr_sum,
                                             __ubuf__ float* ub_scales, __ubuf__ float* ub_bases,
                                             __ubuf__ float* ub_pre, __ubuf__ float* ub_post,
                                             __ubuf__ float* ub_comb_logits, __ubuf__ float* ub_comb,
                                             float hc_norm_eps, float hc_pre_eps, float hc_post_scale,
                                             float sinkhorn_eps, uint32_t num_sinkhorn_iters) {
    pre_post_and_comb_logits<SHAPE_H, SHAPE_N, BLOCK_M, kNumRoutes>(
        ub_prenorm, ub_hc_sqr_sum, ub_scales, ub_bases, ub_pre, ub_post, ub_comb_logits,
        hc_norm_eps, hc_pre_eps, hc_post_scale);

    // Make combination-logit stores visible to Sinkhorn loads
    asc_mem_bar(VST_VLD);
    mix_sinkhorn<BLOCK_M, kNumRoutes>(
        ub_comb_logits, ub_comb, sinkhorn_eps, num_sinkhorn_iters);
}

// Convert square sums to scale / sqrt(mean square + eps) in registers
template <uint32_t SHAPE_H>
__simd_callee__ inline void get_rmsnorm_scale(vector_float& rms_scale, float rmsnorm_eps,
                                              float rmsnorm_scale, vector_bool mask_b32) {
    vector_float one;
    asc_duplicate_scalar(one, 1.0f, mask_b32);
    asc_mul_scalar(rms_scale, rms_scale, 1.0f / SHAPE_H, mask_b32);
    asc_add_scalar(rms_scale, rms_scale, rmsnorm_eps, mask_b32);
    asc_sqrt(rms_scale, rms_scale, mask_b32);
    asc_div(rms_scale, one, rms_scale, mask_b32);
    asc_mul_scalar(rms_scale, rms_scale, rmsnorm_scale, mask_b32);
}

template <uint32_t SHAPE_H, uint32_t BLOCK_M, uint32_t kNumKSplits, uint32_t kSqrSumStride>
__simd_vf__ inline void vf_reduce_rmsnorm_scale(__ubuf__ float* ub_rms_sqr_sum,
                                                float rmsnorm_eps, float rmsnorm_scale) {
    constexpr uint32_t VL_b32 = sizeof(vector_float) / sizeof(float);

    static_assert(BLOCK_M > 0 and BLOCK_M <= VL_b32);
    uint32_t actual_m = BLOCK_M;
    const auto m_mask_b32 = asc_update_mask_b32(actual_m);

    // Accumulate K splits in order
    vector_float rms_scale, partial;
    asc_loadalign(rms_scale, ub_rms_sqr_sum);
    for (uint32_t split_idx = 1; split_idx < kNumKSplits; ++ split_idx) {
        asc_loadalign(partial, ub_rms_sqr_sum + split_idx * kSqrSumStride);
        asc_add(rms_scale, rms_scale, partial, m_mask_b32);
    }

    // Compute and store RMS scales in split 0
    get_rmsnorm_scale<SHAPE_H>(
        rms_scale, rmsnorm_eps, rmsnorm_scale, m_mask_b32);

    asc_storealign(ub_rms_sqr_sum, rms_scale, m_mask_b32);
}

// Normalize to BF16, then quantize the rounded values
template <uint32_t BLOCK_H, uint32_t SUB_BLOCK_H, uint32_t kSFStride = 1, bool kStoreFP8 = true>
__simd_vf__ inline void vf_norm_quant_row(__ubuf__ bfloat16_t* ub_y_bf16, __ubuf__ float* ub_rms_scale,
                                          __ubuf__ bfloat16_t* ub_rmsnorm_weight, __ubuf__ float8_e4m3_t* ub_y_fp8,
                                          __ubuf__ uint16_t* ub_y_sf, uint16_t sf_offset = 0) {
    constexpr uint32_t VL_b16 = sizeof(vector_bfloat16_t) / sizeof(bfloat16_t);

    constexpr uint32_t kQuantBlockH = MX_SF_DIVISOR / 2;  // Two H32 scales per packed SF
    constexpr uint32_t kNumQuantBlocksPerPair = 2 * SUB_BLOCK_H / kQuantBlockH;
    static_assert(SUB_BLOCK_H == VL_b16 and BLOCK_H % (2 * SUB_BLOCK_H) == 0 and BLOCK_H / kQuantBlockH <= VL_b16);

    const auto mask_b8 = asc_create_mask_b8(PAT_ALL);
    const auto mask_b16 = asc_create_mask_b16(PAT_ALL);
    const auto mask_b32 = asc_create_mask_b32(PAT_ALL);

    vector_float rms_scale;
    asc_loadalign_brc(rms_scale, ub_rms_scale);

    // Lane l collects H32 group l: pair = l / 8, group within pair = l % 8
    vector_int16_t lane_idx;
    vector_uint16_t quant_block_idx_in_pair, h_pair_idx, index_mask, abs_bits_mask, quant_abs_max;
    if constexpr (kStoreFP8) {
        asc_arange(lane_idx, int16_t(0));
        asc_duplicate_scalar(index_mask, uint16_t(kNumQuantBlocksPerPair - 1), mask_b16);
        asc_and(quant_block_idx_in_pair, reinterpret_cast<vector_uint16_t&>(lane_idx), index_mask, mask_b16);
        asc_shiftright_scalar(h_pair_idx, reinterpret_cast<vector_uint16_t&>(lane_idx), uint16_t(__builtin_ctz(kNumQuantBlocksPerPair)), mask_b16);
        asc_duplicate_scalar(abs_bits_mask, uint16_t(0x7fff), mask_b16);
        asc_duplicate_scalar(quant_abs_max, uint16_t(0), mask_b16);
    }

    // Keep BF16 Y deinterleaved: [0] = H even, [1] = H odd
    vector_bfloat16_t norm_y_bf16[BLOCK_H / (2 * SUB_BLOCK_H)][2];
    #pragma unroll
    for (uint32_t h_idx = 0; h_idx < BLOCK_H; h_idx += 2 * SUB_BLOCK_H) {
        vector_bfloat16_t input_y[2], input_weight[2];
        asc_loadalign_deintlv(input_y[0], input_y[1], ub_y_bf16 + h_idx);
        asc_loadalign_deintlv(input_weight[0], input_weight[1], ub_rmsnorm_weight + h_idx);
        #pragma unroll
        for (uint32_t parity_idx = 0; parity_idx < 2; ++ parity_idx) {
            vector_float y_low, y_high, weight_low, weight_high;
            vector_bfloat16_t result_low, result_high;
            asc_bfloat162float(y_low, input_y[parity_idx], mask_b16);
            asc_bfloat162float_v2(y_high, input_y[parity_idx], mask_b16);
            asc_bfloat162float(weight_low, input_weight[parity_idx], mask_b16);
            asc_bfloat162float_v2(weight_high, input_weight[parity_idx], mask_b16);
            asc_mul(y_low, y_low, rms_scale, mask_b32);
            asc_mul(y_low, y_low, weight_low, mask_b32);
            asc_mul(y_high, y_high, rms_scale, mask_b32);
            asc_mul(y_high, y_high, weight_high, mask_b32);
            asc_float2bfloat16_rn_sat(result_low, y_low, mask_b16);
            asc_float2bfloat16_rn_sat_v2(result_high, y_high, mask_b16);
            asc_or(reinterpret_cast<vector_uint16_t&>(norm_y_bf16[h_idx / (2 * SUB_BLOCK_H)][parity_idx]),
                   reinterpret_cast<vector_uint16_t&>(result_low), reinterpret_cast<vector_uint16_t&>(result_high), mask_b16);
        }
        asc_storealign_intlv(ub_y_bf16 + h_idx, norm_y_bf16[h_idx / (2 * SUB_BLOCK_H)][0], norm_y_bf16[h_idx / (2 * SUB_BLOCK_H)][1]);

        if constexpr (kStoreFP8) {
            // One datablock spans H32 after pairing even and odd elements
            vector_uint16_t abs_even, abs_odd, pair_abs_max, pair_abs_max_broadcast;
            asc_and(abs_even, reinterpret_cast<vector_uint16_t&>(norm_y_bf16[h_idx / (2 * SUB_BLOCK_H)][0]), abs_bits_mask, mask_b16);
            asc_and(abs_odd, reinterpret_cast<vector_uint16_t&>(norm_y_bf16[h_idx / (2 * SUB_BLOCK_H)][1]), abs_bits_mask, mask_b16);
            asc_max(pair_abs_max, abs_even, abs_odd, mask_b16);
            asc_reduce_max_datablock(pair_abs_max, pair_abs_max, mask_b16);
            asc_gather(pair_abs_max_broadcast, pair_abs_max, quant_block_idx_in_pair);
            vector_bool h_pair_mask_b16;
            asc_eq_scalar(h_pair_mask_b16, h_pair_idx, uint16_t(h_idx / (2 * SUB_BLOCK_H)), mask_b16);
            asc_select(quant_abs_max, pair_abs_max_broadcast, quant_abs_max, h_pair_mask_b16);
        }
    }

    if constexpr (kStoreFP8) {
        // Widen dense BF16 amax lanes to two contiguous FP32 vectors
        vector_uint16_t zero;
        vector_float amax[2];
        asc_duplicate_scalar(zero, uint16_t(0), mask_b16);
        asc_intlv(reinterpret_cast<vector_uint16_t&>(amax[0]), reinterpret_cast<vector_uint16_t&>(amax[1]), zero, quant_abs_max);

        // Match TileKernels: clamp amax, round scale upward, then cast inverse scale to BF16
        vector_uint32_t scale_exponents[2], exponent_bias_sum;
        vector_bfloat16_t inverse_scales[2];
        asc_duplicate_scalar(exponent_bias_sum, uint32_t(254), mask_b32);
        #pragma unroll
        for (uint32_t vector_idx = 0; vector_idx < 2; ++ vector_idx) {
            asc_max_scalar(amax[vector_idx], amax[vector_idx], 1e-4f, mask_b32);
            asc_mul_scalar(amax[vector_idx], amax[vector_idx], 1.0f / 448.0f, mask_b32);
            asc_add_scalar(scale_exponents[vector_idx], reinterpret_cast<vector_uint32_t&>(amax[vector_idx]), uint32_t(-1), mask_b32);
            asc_shiftright_scalar(scale_exponents[vector_idx], scale_exponents[vector_idx], uint32_t(23), mask_b32);
            asc_add_scalar(scale_exponents[vector_idx], scale_exponents[vector_idx], uint32_t(1), mask_b32);

            vector_uint32_t inverse_bits;
            asc_sub(inverse_bits, exponent_bias_sum, scale_exponents[vector_idx], mask_b32);
            asc_shiftleft_scalar(inverse_bits, inverse_bits, uint32_t(23), mask_b32);
            asc_float2bfloat16_rn_sat(inverse_scales[vector_idx], reinterpret_cast<vector_float&>(inverse_bits), mask_b16);
        }

        // Compact the low halfwords back into H32 group order
        vector_uint16_t scale_exponent, inverse_scale_bits, unused;
        asc_deintlv(scale_exponent, unused,
                    reinterpret_cast<vector_uint16_t&>(scale_exponents[0]), reinterpret_cast<vector_uint16_t&>(scale_exponents[1]));
        asc_deintlv(inverse_scale_bits, unused,
                    reinterpret_cast<vector_uint16_t&>(inverse_scales[0]), reinterpret_cast<vector_uint16_t&>(inverse_scales[1]));
        // Pack two exponents per uint16 and scatter to the requested SF stride
        vector_uint8_t packed_sf;
        asc_pack_to_low(packed_sf, scale_exponent);
        vector_int16_t sf_idx;
        asc_arange(sf_idx, int16_t(0));
        asc_mul_scalar(sf_idx, sf_idx, int16_t(kSFStride), mask_b16);
        asc_add_scalar(sf_idx, sf_idx, int16_t(sf_offset), mask_b16);
        uint32_t num_sf_pairs = BLOCK_H / MX_SF_DIVISOR;
        const auto sf_pair_mask_b16 = asc_update_mask_b16(num_sf_pairs);
        asc_scatter(ub_y_sf, reinterpret_cast<vector_uint16_t&>(packed_sf), reinterpret_cast<vector_uint16_t&>(sf_idx), sf_pair_mask_b16);

        // inverse_scale_idx = h_idx/32 + lane/16 for both even and odd H vectors
        vector_uint16_t inverse_scale_base_idx;
        asc_shiftright_scalar(inverse_scale_base_idx, reinterpret_cast<vector_uint16_t&>(lane_idx), uint16_t(__builtin_ctz(kQuantBlockH / 2)), mask_b16);

        #pragma unroll
        for (uint32_t h_idx = 0; h_idx < BLOCK_H; h_idx += 2 * SUB_BLOCK_H) {
            vector_bfloat16_t inverse_scale;
            vector_uint16_t inverse_scale_idx;
            asc_add_scalar(inverse_scale_idx, inverse_scale_base_idx, uint16_t(h_idx / kQuantBlockH), mask_b16);
            asc_gather(inverse_scale, reinterpret_cast<vector_bfloat16_t&>(inverse_scale_bits), inverse_scale_idx);

            vector_bfloat16_t scaled_y_even, scaled_y_odd;
            vector_float y[4];
            asc_mul(scaled_y_even, norm_y_bf16[h_idx / (2 * SUB_BLOCK_H)][0], inverse_scale, mask_b16);
            asc_mul(scaled_y_odd, norm_y_bf16[h_idx / (2 * SUB_BLOCK_H)][1], inverse_scale, mask_b16);
            asc_bfloat162float(y[0], scaled_y_even, mask_b16);
            asc_bfloat162float(y[1], scaled_y_odd, mask_b16);
            asc_bfloat162float_v2(y[2], scaled_y_even, mask_b16);
            asc_bfloat162float_v2(y[3], scaled_y_odd, mask_b16);

            vector_fp8_e4m3fn_t fp8[4];
            vector_uint8_t packed;
            asc_float2e4m3_rn_sat(fp8[0], y[0], mask_b8);
            asc_float2e4m3_rn_sat_v2(fp8[1], y[1], mask_b8);
            asc_float2e4m3_rn_sat_v3(fp8[2], y[2], mask_b8);
            asc_float2e4m3_rn_sat_v4(fp8[3], y[3], mask_b8);
            asc_or(packed, reinterpret_cast<vector_uint8_t&>(fp8[0]), reinterpret_cast<vector_uint8_t&>(fp8[1]), mask_b8);
            asc_or(packed, packed, reinterpret_cast<vector_uint8_t&>(fp8[2]), mask_b8);
            asc_or(packed, packed, reinterpret_cast<vector_uint8_t&>(fp8[3]), mask_b8);
            asc_storealign(reinterpret_cast<__ubuf__ uint8_t*>(ub_y_fp8 + h_idx), packed, mask_b8);
        }
    }
}

template <
    uint32_t BLOCK_M, uint32_t BLOCK_H, uint32_t SUB_BLOCK_H,
    uint32_t kSFStride, bool kStoreFP8, uint32_t kSFRowStride,
    bool kNormalize = true, bool kPrepareQuant = true, bool kApplyQuant = true
>
__simd_vf__ inline void vf_norm_quant_block(__ubuf__ bfloat16_t* y, __ubuf__ float* scale,
                                          __ubuf__ bfloat16_t* weight, __ubuf__ float8_e4m3_t* fp8,
                                          __ubuf__ uint16_t* sf, __ubuf__ uint16_t* amax) {
    constexpr uint32_t kQuantBlockH = MX_SF_DIVISOR / 2;
    constexpr uint32_t kNumGroups = 2 * SUB_BLOCK_H / kQuantBlockH;
    static_assert(BLOCK_M * kNumGroups <= sizeof(vector_uint16_t) / sizeof(uint16_t));
    const auto mask_b8 = asc_create_mask_b8(PAT_ALL);
    const auto mask_b16 = asc_create_mask_b16(PAT_ALL);
    const auto mask_b32 = asc_create_mask_b32(PAT_ALL);
    vector_int16_t lane_idx;
    asc_arange(lane_idx, int16_t(0));
    auto unsigned_lane_idx = reinterpret_cast<vector_uint16_t&>(lane_idx);
    vector_uint16_t group_idx, row_group_idx, group_mask, abs_mask, inverse_base_idx, sf_base_idx;
    asc_duplicate_scalar(group_mask, uint16_t(kNumGroups - 1), mask_b16);
    asc_and(group_idx, unsigned_lane_idx, group_mask, mask_b16);
    asc_shiftright_scalar(row_group_idx, unsigned_lane_idx, uint16_t(__builtin_ctz(kNumGroups)), mask_b16);
    asc_duplicate_scalar(abs_mask, uint16_t(0x7fff), mask_b16);
    asc_shiftright_scalar(inverse_base_idx, unsigned_lane_idx, uint16_t(__builtin_ctz(kQuantBlockH / 2)), mask_b16);
    vector_uint16_t sf_row_idx, sf_col_idx;
    asc_shiftright_scalar(sf_row_idx, unsigned_lane_idx, uint16_t(__builtin_ctz(kNumGroups / 2)), mask_b16);
    asc_duplicate_scalar(group_mask, uint16_t(kNumGroups / 2 - 1), mask_b16);
    asc_and(sf_col_idx, unsigned_lane_idx, group_mask, mask_b16);
    asc_mul_scalar(sf_row_idx, sf_row_idx, uint16_t(kSFRowStride), mask_b16);
    asc_mul_scalar(sf_col_idx, sf_col_idx, uint16_t(kSFStride), mask_b16);
    asc_add(sf_base_idx, sf_row_idx, sf_col_idx, mask_b16);
    uint32_t num_sf_words = BLOCK_M * kNumGroups / 2;
    const auto sf_mask_b16 = asc_update_mask_b16(num_sf_words);

    #pragma unroll 1
    for (uint32_t h_idx = 0; h_idx < BLOCK_H; h_idx += 2 * SUB_BLOCK_H) {
        // Fused passes reuse one slice; split passes retain every H slice between VF calls.
        auto amax_h = amax + ((kNormalize and kApplyQuant) ? 0 : h_idx / (2 * SUB_BLOCK_H) * BLOCK_M * kDataBlockBytes / sizeof(uint16_t));
        if constexpr (kNormalize) {
            vector_bfloat16_t weight_bf16[2];
            vector_float weight_fp32[2][2];
            asc_loadalign_deintlv(weight_bf16[0], weight_bf16[1], weight + h_idx);
            #pragma unroll
            for (uint32_t parity_idx = 0; parity_idx < 2; ++ parity_idx) {
                asc_bfloat162float(weight_fp32[parity_idx][0], weight_bf16[parity_idx], mask_b16);
                asc_bfloat162float_v2(weight_fp32[parity_idx][1], weight_bf16[parity_idx], mask_b16);
            }
            uint32_t num_groups = kNumGroups;
            const auto group_mask_b16 = asc_update_mask_b16(num_groups);
            #pragma unroll 1
            for (uint32_t row_idx = 0; row_idx < BLOCK_M; ++ row_idx) {
                vector_bfloat16_t input_y[2], norm_y[2];
                vector_float rms_scale;
                asc_loadalign_brc(rms_scale, scale + row_idx);
                asc_loadalign_deintlv(input_y[0], input_y[1], y + row_idx * BLOCK_H + h_idx);
                #pragma unroll
                for (uint32_t parity_idx = 0; parity_idx < 2; ++ parity_idx) {
                    vector_float lo, hi;
                    vector_bfloat16_t bf16_lo, bf16_hi;
                    asc_bfloat162float(lo, input_y[parity_idx], mask_b16);
                    asc_bfloat162float_v2(hi, input_y[parity_idx], mask_b16);
                    asc_mul(lo, lo, rms_scale, mask_b32);
                    asc_mul(hi, hi, rms_scale, mask_b32);
                    asc_mul(lo, lo, weight_fp32[parity_idx][0], mask_b32);
                    asc_mul(hi, hi, weight_fp32[parity_idx][1], mask_b32);
                    asc_float2bfloat16_rn_sat(bf16_lo, lo, mask_b16);
                    asc_float2bfloat16_rn_sat_v2(bf16_hi, hi, mask_b16);
                    asc_or(reinterpret_cast<vector_uint16_t&>(norm_y[parity_idx]), reinterpret_cast<vector_uint16_t&>(bf16_lo), reinterpret_cast<vector_uint16_t&>(bf16_hi), mask_b16);
                }
                asc_storealign_intlv(y + row_idx * BLOCK_H + h_idx, norm_y[0], norm_y[1]);
                if constexpr (kStoreFP8) {
                    vector_uint16_t even_abs, odd_abs, group_max;
                    asc_and(even_abs, reinterpret_cast<vector_uint16_t&>(norm_y[0]), abs_mask, mask_b16);
                    asc_and(odd_abs, reinterpret_cast<vector_uint16_t&>(norm_y[1]), abs_mask, mask_b16);
                    asc_max(group_max, even_abs, odd_abs, mask_b16);
                    asc_reduce_max_datablock(group_max, group_max, mask_b16);
                    asc_storealign(amax_h + row_idx * (kDataBlockBytes / sizeof(uint16_t)), group_max, group_mask_b16);
                }
            }
        }
        if constexpr (kStoreFP8 and (kPrepareQuant or kApplyQuant)) {
            vector_uint16_t inverse_bits;
            if constexpr (kPrepareQuant) {
                vector_uint16_t quant_abs_max;
                asc_mem_bar(VST_VLD);
                vector_uint16_t amax_idx;
                asc_mul_scalar(amax_idx, row_group_idx, uint16_t(kDataBlockBytes / sizeof(uint16_t)), mask_b16);
                asc_add(amax_idx, amax_idx, group_idx, mask_b16);
                uint32_t num_amax = BLOCK_M * kNumGroups;
                asc_gather(quant_abs_max, amax_h, amax_idx, asc_update_mask_b16(num_amax));
                constexpr uint16_t kMaxBits = __builtin_bit_cast(uint32_t, 448.0f) >> 16;
                constexpr uint16_t kOffset = (kMaxBits >> 7) - 127;
                constexpr uint16_t kBias = 127 - (kMaxBits & 127);
                constexpr uint16_t kMinExponent = ((__builtin_bit_cast(uint32_t, 1e-4f * (1.0f / 448.0f)) - 1) >> 23) + 1;
                constexpr uint16_t kMinBits = ((kMinExponent + kOffset) << 7) | (kMaxBits & 127);
                vector_uint16_t exponent, bias, exceptional_bias;
                vector_bool inf_nan;
                asc_ge_scalar(inf_nan, quant_abs_max, uint16_t(0x7f80), mask_b16);
                asc_duplicate_scalar(bias, uint16_t(kBias - (kOffset << 7)), mask_b16);
                asc_duplicate_scalar(exceptional_bias, uint16_t(127), mask_b16);
                asc_select(bias, exceptional_bias, bias, inf_nan);
                asc_max_scalar(exponent, quant_abs_max, kMinBits, mask_b16);
                asc_add(exponent, exponent, bias, mask_b16);
                asc_shiftright_scalar(exponent, exponent, uint16_t(7), mask_b16);
                asc_duplicate_scalar(bias, uint16_t(254), mask_b16);
                asc_sub(inverse_bits, bias, exponent, mask_b16);
                asc_shiftleft_scalar(inverse_bits, inverse_bits, uint16_t(7), mask_b16);
                vector_uint8_t packed_sf;
                vector_uint16_t sf_idx;
                asc_pack_to_low(packed_sf, exponent);
                asc_add_scalar(sf_idx, sf_base_idx, uint16_t(h_idx / MX_SF_DIVISOR * kSFStride), mask_b16);
                asc_scatter(sf, reinterpret_cast<vector_uint16_t&>(packed_sf), sf_idx, sf_mask_b16);
                // Reuse each consumed amax slice for its inverse scales
                if constexpr (not kApplyQuant) {
                    static_assert(sizeof(vector_uint16_t) <= BLOCK_M * kDataBlockBytes);
                    asc_storealign(amax_h, inverse_bits, mask_b16);
                }
            } else {
                asc_mem_bar(VST_VLD);
                asc_loadalign(inverse_bits, amax_h);
            }
            if constexpr (kApplyQuant) {
                #pragma unroll 1
                for (uint32_t row_idx = 0; row_idx < BLOCK_M; ++ row_idx) {
                    vector_bfloat16_t norm_y[2], inverse_scale, scaled[2];
                    vector_uint16_t inverse_idx;
                    asc_loadalign_deintlv(norm_y[0], norm_y[1], y + row_idx * BLOCK_H + h_idx);
                    asc_add_scalar(inverse_idx, inverse_base_idx, uint16_t(row_idx * kNumGroups), mask_b16);
                    asc_gather(inverse_scale, reinterpret_cast<vector_bfloat16_t&>(inverse_bits), inverse_idx);
                    asc_mul(scaled[0], norm_y[0], inverse_scale, mask_b16);
                    asc_mul(scaled[1], norm_y[1], inverse_scale, mask_b16);
                    vector_float value[4];
                    asc_bfloat162float(value[0], scaled[0], mask_b16);
                    asc_bfloat162float(value[1], scaled[1], mask_b16);
                    asc_bfloat162float_v2(value[2], scaled[0], mask_b16);
                    asc_bfloat162float_v2(value[3], scaled[1], mask_b16);
                    vector_fp8_e4m3fn_t quantized[4];
                    vector_uint8_t packed;
                    asc_float2e4m3_rn_sat(quantized[0], value[0], mask_b8);
                    asc_float2e4m3_rn_sat_v2(quantized[1], value[1], mask_b8);
                    asc_float2e4m3_rn_sat_v3(quantized[2], value[2], mask_b8);
                    asc_float2e4m3_rn_sat_v4(quantized[3], value[3], mask_b8);
                    asc_or(packed, reinterpret_cast<vector_uint8_t&>(quantized[0]), reinterpret_cast<vector_uint8_t&>(quantized[1]), mask_b8);
                    asc_or(packed, packed, reinterpret_cast<vector_uint8_t&>(quantized[2]), mask_b8);
                    asc_or(packed, packed, reinterpret_cast<vector_uint8_t&>(quantized[3]), mask_b8);
                    asc_storealign(reinterpret_cast<__ubuf__ uint8_t*>(fp8 + row_idx * BLOCK_H + h_idx), packed, mask_b8);
                }
            }
        }
    }
}

} // namespace deep_gemm::mega_mhc

namespace deep_gemm::mega_mhc {

using namespace layout::mega_mhc;

#ifdef MHC_REPLAY
// A suffix may start at any lane of a column-major [20, 16] scale tile.
// MTE3 needs an aligned UB source, so shift the suffix to lane zero. Only
// the requested prefix of each column is transferred to GM.
template <uint32_t Words>
__simd_vf__ inline void vf_replay_sf(__ubuf__ uint16_t* dst, __ubuf__ uint16_t* src, uint32_t offset) {
    constexpr uint32_t lanes = sizeof(vector_uint16_t) / sizeof(uint16_t);
    vector_int16_t indices;
    asc_arange(indices, int16_t(offset));
    asc_mem_bar(VST_VLD);
    uint32_t remaining = Words - offset;
    for (uint32_t i = 0; i < Words; i += lanes) {
        const auto mask = asc_update_mask_b16(remaining);
        vector_uint16_t values;
        asc_gather(values, src + i, reinterpret_cast<vector_uint16_t&>(indices), mask);
        asc_storealign(dst + i, values, mask);
    }
}
#endif

template <
    uint32_t SHAPE_H, uint32_t BLOCK_M, uint32_t BLOCK_H, uint32_t SUB_BLOCK_H,
    uint32_t kNumKSplits, uint32_t kMainUBEndOffset,
    uint32_t kBufOffset, bool kIsSFRowMajor,
    bool kStoreBF16, bool kStoreFP8, uint32_t kRMSSqrSumBlockM, bool kSplitNormQuant,
    uint32_t kFixedAIVs = 0
>
struct NormQuantEpilogue {
#ifdef MHC_REPLAY
    const ReplayPlan* replay;
#endif
    // Computation and task partitioning
    static_assert(SHAPE_H % BLOCK_H == 0 and BLOCK_H % SUB_BLOCK_H == 0);
    static constexpr uint32_t kNumHBlocks = SHAPE_H / BLOCK_H;
    static constexpr uint32_t kNumTasksPerMBlock = kNumHBlocks;
    static constexpr uint32_t kNumStepsPerTask = BLOCK_M;

    // Block Y and FP8 reuse the main UB region after its final stores complete
    static constexpr ub_ptr<bfloat16_t> ub_block_y{BLOCK_M, BLOCK_H};
    static constexpr ub_ptr<float8_e4m3_t> ub_block_fp8{BLOCK_M, BLOCK_H, ub_block_y.offset(1)};
    static constexpr uint32_t kUBOffset = aligned(kMainUBEndOffset > ub_block_fp8.offset(1) ? kMainUBEndOffset : ub_block_fp8.offset(1), sizeof(vector_float));

    // Y buffers and stages
    static constexpr uint32_t kNumYBF16Stages = 4;
    static constexpr ub_ptr<bfloat16_t> ub_y_bf16{1, BLOCK_H, kUBOffset};

    // RMSNorm buffers and stages
    static constexpr uint32_t kNumRMSNormWeightStages = 1;
    static constexpr uint32_t kNumRMSSqrSumStages = 2;
    static constexpr ub_ptr<bfloat16_t> ub_rmsnorm_weight{1, SHAPE_H, ub_y_bf16.offset(kNumYBF16Stages)};
    static constexpr ub_ptr<float> ub_rms_sqr_sum{kNumKSplits, aligned(BLOCK_M, kDataBlockBytes / sizeof(float)), ub_rmsnorm_weight.offset(kNumRMSNormWeightStages)};

    // Quant output buffers and stages
    static constexpr uint32_t kNumSFStages = 2;
    static constexpr uint32_t kNumSFPairsPerRow = BLOCK_H / MX_SF_DIVISOR;
    static constexpr uint32_t kNumYFP8Stages = kNumYBF16Stages;
    static constexpr ub_ptr<float8_e4m3_t> ub_y_fp8{1, BLOCK_H, ub_rms_sqr_sum.offset(kNumRMSSqrSumStages)};
    static constexpr ub_ptr<uint16_t> ub_y_sf{kIsSFRowMajor ? BLOCK_M : kNumSFPairsPerRow,
        aligned(kIsSFRowMajor ? kNumSFPairsPerRow : BLOCK_M, kDataBlockBytes / sizeof(uint16_t)), ub_y_fp8.offset(kNumYFP8Stages)};
    static constexpr uint32_t kSFStride = kIsSFRowMajor ? 1 : ub_y_sf.shape_n;
    static constexpr uint32_t kSFRowStride = kIsSFRowMajor ? ub_y_sf.shape_n : 1;

    // Buffer IDs and capacity constraints
    // Y and FP8 share one ID through the load, compute and store sequence
    static constexpr uint32_t kYFP8BufOffset = kBufOffset;
    static constexpr uint32_t kYBF16BufOffset = kYFP8BufOffset;
    static constexpr uint32_t kRMSSqrSumBufOffset = kYFP8BufOffset + kNumYFP8Stages;
    static constexpr uint32_t kSFBufOffset = kRMSSqrSumBufOffset + kNumRMSSqrSumStages;
    static constexpr uint32_t kRMSNormWeightBufOffset = kSFBufOffset + kNumSFStages;

    // Block mode borrows row slot 1 only for the early BF16 store
    // Row slot 0 remains held through block Norm/Quant and the final MTE3 store
    static constexpr uint32_t kBlockYBF16StoreBufId = kYBF16BufOffset + 1;

    // Resource boundaries
#ifdef MHC_REPLAY
    // Use the same stage lock for the original tile and its aligned copy.
    static constexpr uint32_t kUBEndOffset = ub_y_sf.offset(2 * kNumSFStages);
#else
    static constexpr uint32_t kUBEndOffset = ub_y_sf.offset(kNumSFStages);
#endif
    static constexpr uint32_t kBufEndOffset = kRMSNormWeightBufOffset + kNumRMSNormWeightStages;

    // Storage and synchronization constraints
    static_assert(kUBEndOffset <= UBSizeBytes);
    static_assert(kBufEndOffset <= 32);
    // The prefetch window must not reuse an RMS slot before its last row is consumed
    static_assert(kNumYBF16Stages <= (kNumRMSSqrSumStages - 1) * kNumStepsPerTask + 1);

    __aicore__ static constexpr uint32_t get_ub_end_offset() { return kUBEndOffset; }

    // Runtime inputs
    uint32_t shape_m;
    uint32_t aiv_idx;
    gm_ptr<bfloat16_t> gm_y_bf16;
    gm_ptr<bfloat16_t> gm_rmsnorm_weight;
    gm_ptr<float8_e4m3_t> gm_y_fp8;
    gm_ptr<uint16_t, kIsSFRowMajor ? Major::K : Major::MN> gm_y_sf;
    gm_ptr<float> gm_rms_sqr_sum;
    const uint32_t num_aiv_cores;
    float rmsnorm_eps;
    float rmsnorm_scale;

    // Task admission and step cursors
    const uint32_t num_tasks = ceil_div(shape_m, BLOCK_M) * kNumTasksPerMBlock;
    uint32_t num_ready_tasks = 0;
    uint32_t prefetch_step_idx = 0;
    uint32_t norm_quant_step_idx = 0;

    __aicore__ NormQuantEpilogue(const NormArgs& args, uint32_t shape_m, uint32_t aiv_idx,
                                uint32_t num_aiv_cores, gm_ptr<float> gm_rms_sqr_sum)
        : shape_m(shape_m), aiv_idx(aiv_idx), gm_y_bf16(args.y_bf16), gm_rmsnorm_weight(args.weight),
          gm_y_fp8(args.y_fp8), gm_y_sf(args.y_sf_stride, args.y_sf.addr), gm_rms_sqr_sum(gm_rms_sqr_sum),
          num_aiv_cores(num_aiv_cores), rmsnorm_eps(args.eps), rmsnorm_scale(args.scale) {}

    __aicore__ inline uint32_t aivs() const {
        return kFixedAIVs != 0 ? kFixedAIVs : num_aiv_cores;
    }

    __aicore__ inline bool has_ready_steps() const {
        return aiv_idx + norm_quant_step_idx / kNumStepsPerTask * aivs() < num_ready_tasks;
    }

    // Admit the chunk's global M range after the caller joins its completion notification
    __aicore__ inline void prepare(uint32_t num_m_blocks) {
        if (num_ready_tasks == 0 and aiv_idx < num_tasks) {
            // A single task or whole H waves keep this AIV on one weight tile.
            const bool fixed_h = num_tasks <= aivs() or aivs() % kNumHBlocks == 0;
            const uint32_t num_weight_elems = fixed_h ? BLOCK_H : SHAPE_H;
            const uint32_t h_idx = fixed_h ? aiv_idx % kNumHBlocks * BLOCK_H : 0;
            asc_lock(PIPE_MTE2, kRMSNormWeightBufOffset);
            copy_gm_to_ub(ub_rmsnorm_weight.ptr() + h_idx, gm_rmsnorm_weight.ptr() + h_idx, 1, num_weight_elems,
                          num_weight_elems * sizeof(bfloat16_t), asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
            asc_unlock(PIPE_MTE2, kRMSNormWeightBufOffset);
        }
        num_ready_tasks = min(num_ready_tasks + num_m_blocks * kNumTasksPerMBlock, num_tasks);
    }

    __aicore__ inline void load_rms_sqr_sum_gm2ub(uint32_t m_idx, uint32_t stage_idx) {
        const uint32_t actual_m = min(shape_m - m_idx, BLOCK_M);
        const uint64_t workspace_m_idx = m_idx / kRMSSqrSumBlockM * kRMSSqrSumBlockM * kNumKSplits + m_idx % kRMSSqrSumBlockM;
        asc_lock(PIPE_MTE2, kRMSSqrSumBufOffset + stage_idx);
        asc_copy_gm2ub_align(ub_rms_sqr_sum[stage_idx].ptr(), gm_rms_sqr_sum.index(workspace_m_idx, 0).ptr(),
                             kNumKSplits, actual_m * sizeof(float), 0, 0, false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
                             kRMSSqrSumBlockM * sizeof(float), ub_rms_sqr_sum.shape_n * sizeof(float));
        asc_unlock(PIPE_MTE2, kRMSSqrSumBufOffset + stage_idx);
    }

    __aicore__ inline void load_y_bf16_gm2ub(uint32_t m_idx, uint32_t h_idx, uint32_t stage_idx) {
        asc_lock(PIPE_MTE2, kYBF16BufOffset + stage_idx);
        copy_gm_to_ub(ub_y_bf16[stage_idx].ptr(), gm_y_bf16.index(m_idx, h_idx).ptr(),
                      1, BLOCK_H, SHAPE_H * sizeof(bfloat16_t), asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
        asc_unlock(PIPE_MTE2, kYBF16BufOffset + stage_idx);
    }

    // Issue bounded lookahead without changing the consumer cursor
    __aicore__ inline void prefetch(uint32_t num_steps = 1) {
        for (uint32_t step_idx = 0; step_idx < num_steps; ++ step_idx) {
            const uint32_t task_idx_in_core = prefetch_step_idx / kNumStepsPerTask;
            const uint32_t task_idx = aiv_idx + task_idx_in_core * aivs();
            if (task_idx >= num_ready_tasks)
                return;
            if (prefetch_step_idx >= norm_quant_step_idx + kNumYBF16Stages)
                return;
            const uint32_t m_idx = task_idx / kNumHBlocks * BLOCK_M + prefetch_step_idx % BLOCK_M;
            const uint32_t h_idx = task_idx % kNumHBlocks * BLOCK_H;
            if (m_idx >= shape_m) {
                prefetch_step_idx = (task_idx_in_core + 1) * kNumStepsPerTask;
                return;
            }
            if (prefetch_step_idx % kNumStepsPerTask == 0)
                load_rms_sqr_sum_gm2ub(m_idx, task_idx_in_core % kNumRMSSqrSumStages);
            load_y_bf16_gm2ub(m_idx, h_idx, prefetch_step_idx % kNumYBF16Stages);
            ++ prefetch_step_idx;
        }
    }

    __aicore__ inline void prefetch_all_stages() {
        prefetch(kNumYBF16Stages);
    }

    __aicore__ inline void store_sf_ub2gm(uint32_t m_idx, uint32_t h_idx, uint32_t stage_idx) {
        const uint32_t sub_m_idx = m_idx % BLOCK_M;
#ifdef MHC_REPLAY
        static_assert(!kIsSFRowMajor && BLOCK_M == 16);
        replay->emit(m_idx - sub_m_idx, sub_m_idx + 1, [&](uint32_t src, uint32_t dst, uint32_t length) __aicore__ {
            auto* tile = ub_y_sf[stage_idx].ptr();
            if (src != 0) {
                auto* aligned = ub_y_sf[kNumSFStages + stage_idx].ptr();
                asc_lock(PIPE_V, kSFBufOffset + stage_idx);
                vf_replay_sf<kNumSFPairsPerRow * BLOCK_M>(aligned, tile, src);
                asc_unlock(PIPE_V, kSFBufOffset + stage_idx);
                tile = aligned;
            }
            asc_lock(PIPE_MTE3, kSFBufOffset + stage_idx);
            asc_copy_ub2gm_align(gm_y_sf.index(dst, h_idx / MX_SF_DIVISOR).ptr(), tile,
                                 kNumSFPairsPerRow, length * sizeof(uint16_t), asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
                                 gm_y_sf.stride_outer * sizeof(uint16_t), ub_y_sf.shape_n * sizeof(uint16_t));
            asc_unlock(PIPE_MTE3, kSFBufOffset + stage_idx);
        });
#else
        asc_lock(PIPE_MTE3, kSFBufOffset + stage_idx);
        asc_copy_ub2gm_align(gm_y_sf.index(m_idx - sub_m_idx, h_idx / MX_SF_DIVISOR).ptr(), ub_y_sf[stage_idx].ptr(),
                             kIsSFRowMajor ? sub_m_idx + 1 : kNumSFPairsPerRow, (kIsSFRowMajor ? kNumSFPairsPerRow : sub_m_idx + 1) * sizeof(uint16_t),
                             kIsSFRowMajor ? static_cast<asc_store_l2_cache_mode>(12) : asc_store_l2_cache_mode::NORMAL_LAST_VICTIM, gm_y_sf.stride_outer * sizeof(uint16_t), ub_y_sf.shape_n * sizeof(uint16_t));
        asc_unlock(PIPE_MTE3, kSFBufOffset + stage_idx);
#endif
    }

    // Block mode may reuse the main UB region only after its final chunk completes
    // use_block requires a full M block at its first row, with no pending row prefetches
    __aicore__ inline void step(bool use_block = false) {
        const uint32_t task_idx_in_core = norm_quant_step_idx / kNumStepsPerTask;
        const uint32_t task_idx = aiv_idx + task_idx_in_core * aivs();
        if (task_idx >= num_ready_tasks)
            return;

        const uint32_t sub_m_idx = norm_quant_step_idx % BLOCK_M;
        const uint32_t m_idx = task_idx / kNumHBlocks * BLOCK_M + sub_m_idx;
        if (m_idx >= shape_m) {
            // Match prefetch tail skipping to keep Y/FP8 stages aligned
            norm_quant_step_idx = (task_idx_in_core + 1) * kNumStepsPerTask;
            return;
        }

        // Select storage and row count once; the rest shares one compute/store sequence
        static_assert(BLOCK_M * kDataBlockBytes <= BLOCK_H * sizeof(bfloat16_t));
        const uint32_t num_rows = use_block ? BLOCK_M : 1;
        const uint32_t stage_idx = use_block ? 0 : norm_quant_step_idx % kNumYFP8Stages;
        const uint32_t h_idx = task_idx % kNumHBlocks * BLOCK_H;
        const uint32_t rms_stage_idx = task_idx_in_core % kNumRMSSqrSumStages;
        const uint32_t sf_stage_idx = task_idx_in_core % kNumSFStages;
        const auto ub_y_bf16_ptr = use_block ? ub_block_y.ptr() : ub_y_bf16[stage_idx].ptr();
        const auto ub_y_fp8_ptr = use_block ? ub_block_fp8.ptr() : ub_y_fp8[stage_idx].ptr();
        const auto ub_rms_scale_ptr = ub_rms_sqr_sum[rms_stage_idx].ptr() + sub_m_idx;
        const uint32_t rms_sqr_sum_buf_id = kRMSSqrSumBufOffset + rms_stage_idx;

        // Blocks load together; row inputs are prefetched by the caller
        if (use_block) {
            load_rms_sqr_sum_gm2ub(m_idx, rms_stage_idx);
            asc_lock(PIPE_MTE2, kYBF16BufOffset + stage_idx);
            copy_gm_to_ub(ub_y_bf16_ptr, gm_y_bf16.index(m_idx, h_idx).ptr(), num_rows, BLOCK_H,
                          SHAPE_H * sizeof(bfloat16_t), asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
            asc_unlock(PIPE_MTE2, kYBF16BufOffset + stage_idx);
        }

        // Reduce RMS square sums once per task
        if (sub_m_idx == 0) {
            asc_lock(PIPE_V, rms_sqr_sum_buf_id);
            vf_reduce_rmsnorm_scale<SHAPE_H, BLOCK_M, kNumKSplits, ub_rms_sqr_sum.shape_n>(
                ub_rms_sqr_sum[rms_stage_idx].ptr(), rmsnorm_eps, rmsnorm_scale);
            asc_unlock(PIPE_V, rms_sqr_sum_buf_id);
        }

        // Normalize and quantize Y; input Y and FP8 share one buffer ID
        asc_lock(PIPE_V, kYFP8BufOffset + stage_idx);
        asc_lock(PIPE_V, kRMSNormWeightBufOffset);
        asc_lock(PIPE_V, rms_sqr_sum_buf_id);
        kStoreFP8 ? asc_lock(PIPE_V, kSFBufOffset + sf_stage_idx) : void();
        if (use_block) {
            // amax/inverse scales reuse row Y stage 0, protected by the outer slot-0 lock
            // The separate slot-1 ID below publishes BF16 readiness; it does not own amax
            if constexpr (kSplitNormQuant) {
                static_assert(BLOCK_H / (2 * SUB_BLOCK_H) * BLOCK_M * kDataBlockBytes <= BLOCK_H * sizeof(bfloat16_t));
                asc_lock(PIPE_V, kBlockYBF16StoreBufId);
                vf_norm_quant_block<
                    BLOCK_M, BLOCK_H, SUB_BLOCK_H, kSFStride, kStoreFP8, kSFRowStride,
                    /*kNormalize=*/true, /*kPrepareQuant=*/false, /*kApplyQuant=*/false>(
                    ub_y_bf16_ptr, ub_rms_scale_ptr, ub_rmsnorm_weight.ptr() + h_idx,
                    ub_y_fp8_ptr, ub_y_sf[sf_stage_idx].ptr(), reinterpret_cast<__ubuf__ uint16_t*>(ub_y_bf16.ptr()));
                asc_unlock(PIPE_V, kBlockYBF16StoreBufId);
                asc_lock(PIPE_MTE3, kBlockYBF16StoreBufId);
                copy_ub_to_gm(gm_y_bf16.index(m_idx, h_idx).ptr(), ub_y_bf16_ptr, num_rows, BLOCK_H,
                              SHAPE_H * sizeof(bfloat16_t), asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM);
                asc_unlock(PIPE_MTE3, kBlockYBF16StoreBufId);
                vf_norm_quant_block<
                    BLOCK_M, BLOCK_H, SUB_BLOCK_H, kSFStride, kStoreFP8, kSFRowStride,
                    /*kNormalize=*/false, /*kPrepareQuant=*/true, /*kApplyQuant=*/false>(
                    ub_y_bf16_ptr, ub_rms_scale_ptr, ub_rmsnorm_weight.ptr() + h_idx,
                    ub_y_fp8_ptr, ub_y_sf[sf_stage_idx].ptr(), reinterpret_cast<__ubuf__ uint16_t*>(ub_y_bf16.ptr()));
                asc_unlock(PIPE_V, kSFBufOffset + sf_stage_idx);
                store_sf_ub2gm(m_idx + num_rows - 1, h_idx, sf_stage_idx);
                vf_norm_quant_block<
                    BLOCK_M, BLOCK_H, SUB_BLOCK_H, kSFStride, kStoreFP8, kSFRowStride,
                    /*kNormalize=*/false, /*kPrepareQuant=*/false, /*kApplyQuant=*/true>(
                    ub_y_bf16_ptr, ub_rms_scale_ptr, ub_rmsnorm_weight.ptr() + h_idx,
                    ub_y_fp8_ptr, ub_y_sf[sf_stage_idx].ptr(), reinterpret_cast<__ubuf__ uint16_t*>(ub_y_bf16.ptr()));
            } else {
                vf_norm_quant_block<BLOCK_M, BLOCK_H, SUB_BLOCK_H, kSFStride, kStoreFP8, kSFRowStride>(
                    ub_y_bf16_ptr, ub_rms_scale_ptr, ub_rmsnorm_weight.ptr() + h_idx,
                    ub_y_fp8_ptr, ub_y_sf[sf_stage_idx].ptr(), reinterpret_cast<__ubuf__ uint16_t*>(ub_y_bf16.ptr()));
            }
        } else {
            vf_norm_quant_row<BLOCK_H, SUB_BLOCK_H, kSFStride, kStoreFP8>(
                ub_y_bf16_ptr, ub_rms_scale_ptr, ub_rmsnorm_weight.ptr() + h_idx, ub_y_fp8_ptr,
                ub_y_sf[sf_stage_idx].ptr(), sub_m_idx * kSFRowStride);
        }
        (kStoreFP8 and not (kSplitNormQuant and use_block)) ? asc_unlock(PIPE_V, kSFBufOffset + sf_stage_idx) : void();
        asc_unlock(PIPE_V, rms_sqr_sum_buf_id);
        asc_unlock(PIPE_V, kRMSNormWeightBufOffset);
        asc_unlock(PIPE_V, kYFP8BufOffset + stage_idx);

        // Store the requested BF16/FP8 outputs
        asc_lock(PIPE_MTE3, kYFP8BufOffset + stage_idx);
#ifndef MHC_REPLAY
        kStoreFP8 ? copy_ub_to_gm(gm_y_fp8.index(m_idx, h_idx).ptr(), ub_y_fp8_ptr, num_rows, BLOCK_H,
                                  SHAPE_H, kIsSFRowMajor ? static_cast<asc_store_l2_cache_mode>(12) : asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM) : void();
#endif
        (kStoreBF16 and not (kSplitNormQuant and use_block)) ? copy_ub_to_gm(gm_y_bf16.index(m_idx, h_idx).ptr(), ub_y_bf16_ptr, num_rows, BLOCK_H,
                                  SHAPE_H * sizeof(bfloat16_t), asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM) : void();
#ifdef MHC_REPLAY
        // Both QKV inputs follow decoder order. Only the long-range KV input stays dense.
        replay->emit(m_idx, num_rows, [&](uint32_t src, uint32_t dst, uint32_t length) __aicore__ {
            copy_ub_to_gm(gm_y_fp8.index(dst, h_idx).ptr(), ub_y_fp8_ptr + src * BLOCK_H,
                          length, BLOCK_H, SHAPE_H, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM);
            copy_ub_to_gm(replay->query.index(dst, h_idx).ptr(), ub_y_bf16_ptr + src * BLOCK_H,
                          length, BLOCK_H, SHAPE_H * sizeof(bfloat16_t));
        });
#endif
        // MTE3 FIFO also completes the early block BF16 store before slot 0 is reused
        asc_unlock(PIPE_MTE3, kYFP8BufOffset + stage_idx);

        // Store accumulated SF after the block's final valid row
        if (kStoreFP8 and not (kSplitNormQuant and use_block) and (sub_m_idx + num_rows == BLOCK_M or m_idx + num_rows == shape_m))
            store_sf_ub2gm(m_idx + num_rows - 1, h_idx, sf_stage_idx);

        norm_quant_step_idx += num_rows;
#if defined(MHC_PREFILL_REUSE) || defined(MHC_PREFILL_GATE)
        // H slices are distributed round-robin. A complete prefix has the
        // same number of norm steps on every AIV, including the last SF store.
        if constexpr (kFixedAIVs == kNumAIVs) {
            const unsigned prefix = prefill_reuse::prefix_rows(shape_m, kFixedAIVs / 2);
            if (norm_quant_step_idx * kFixedAIVs == prefix * kNumHBlocks)
                asc_sync_intra_arrive(PIPE_MTE3, prefill_reuse::kPrefixReady + 16 * (aiv_idx & 1));
        }
#endif
        if (use_block)
            prefetch_step_idx = norm_quant_step_idx;
    }

    // Drain after the main UB is free; finish prefetched and partial tasks row by row
    __aicore__ inline void drain() {
        while (has_ready_steps()) {
            const uint32_t task_idx_in_core = norm_quant_step_idx / kNumStepsPerTask;
            const uint32_t task_idx = aiv_idx + task_idx_in_core * aivs();
            const uint32_t m_idx = task_idx / kNumHBlocks * BLOCK_M;
            const uint32_t end_step = (task_idx_in_core + 1) * kNumStepsPerTask;
            const bool use_block = norm_quant_step_idx >= prefetch_step_idx and norm_quant_step_idx % BLOCK_M == 0 and shape_m - m_idx >= BLOCK_M;

            if (not use_block and prefetch_step_idx < end_step)
                prefetch(min(kNumYBF16Stages, end_step - prefetch_step_idx));
            step(use_block);
            if (not use_block and prefetch_step_idx < end_step)
                prefetch();
        }
    }
};

template <
    uint32_t SHAPE_H, uint32_t SHAPE_N, uint32_t BLOCK_M, uint32_t kNumRoutes,
    uint32_t kNumKSplits, uint32_t kUBOffset = 0, uint32_t kFixedAIVs = 0
>
struct MixEpilogue {
#ifdef MHC_REPLAY
    const ReplayPlan* replay;
#endif
    static constexpr uint32_t VL_b32 = sizeof(vector_float) / sizeof(float);

    // Resident Mix parameters
    static constexpr ub_ptr<float> ub_mix_scales{1, kDataBlockBytes / sizeof(float), kUBOffset};
    static constexpr ub_ptr<float> ub_mix_bases{1, aligned(SHAPE_N, FRAC_MN), ub_mix_scales.offset(1)};

    // Prenorm and HC square-sum input stages; each stage contains all K splits
    static constexpr uint32_t kNumMixInputStages = 2;
    static constexpr ub_ptr<float> ub_prenorm{kNumKSplits, aligned(BLOCK_M * SHAPE_N, VL_b32), ub_mix_bases.offset(1)};
    static constexpr ub_ptr<float> ub_hc_sqr_sum{kNumKSplits, VL_b32, ub_prenorm.offset(kNumMixInputStages)};

    // Mix coefficient output stages follow the same block-to-stage mapping as inputs
    static constexpr uint32_t kNumMixOutputStages = kNumMixInputStages;
#ifdef MHC_REPLAY
    static constexpr uint32_t kCoeffRows = 2 * BLOCK_M;
#else
    static constexpr uint32_t kCoeffRows = BLOCK_M;
#endif
    static constexpr ub_ptr<float> ub_new_prev_mix{kCoeffRows, kNumRoutes, ub_hc_sqr_sum.offset(kNumMixInputStages)};
    static constexpr ub_ptr<float> ub_new_post_mix{kCoeffRows, kNumRoutes, ub_new_prev_mix.offset(kNumMixOutputStages)};
    static constexpr ub_ptr<float> ub_new_comb_res_mix{BLOCK_M, kNumRoutes * kNumRoutes, ub_new_post_mix.offset(kNumMixOutputStages)};

    // VF-local logits need no stage ring; all accesses stay on PIPE_V
    static constexpr ub_ptr<float> ub_comb_logits{BLOCK_M, kNumRoutes * kNumRoutes, ub_new_comb_res_mix.offset(kNumMixOutputStages)};

    // Event IDs are independent of mutex IDs; input and output use different pipe pairs
    static constexpr uint32_t kMixInputFlagOffset = 0;
    static constexpr uint32_t kMixOutputFlagOffset = 0;
    static constexpr uint32_t kMixParamsFlag = kMixInputFlagOffset + kNumMixInputStages;

private:
    // Resource boundaries
    static constexpr uint32_t kUBEndOffset = ub_comb_logits.offset(1);

    // Storage and synchronization constraints
    static_assert(kUBEndOffset <= UBSizeBytes);
    static_assert(kMixParamsFlag < 8 and kMixOutputFlagOffset + kNumMixOutputStages <= 8);

public:
    __aicore__ static constexpr uint32_t get_ub_end_offset() { return kUBEndOffset; }

    // Runtime inputs
    uint32_t shape_m;
    uint32_t aiv_idx;
    gm_ptr<float> gm_prenorm;
    gm_ptr<float> gm_hc_sqr_sum;
    gm_ptr<float> gm_mix_scales;
    gm_ptr<float> gm_mix_bases;
    gm_ptr<float> gm_new_prev_mix;
    gm_ptr<float> gm_new_post_mix;
    gm_ptr<float> gm_new_comb_res_mix;
    float hc_norm_eps;
    float hc_pre_eps;
    float hc_post_scale;
    float sinkhorn_eps;
    uint32_t num_sinkhorn_iters;
    __aicore__ inline uint32_t aivs() const {
        return kFixedAIVs != 0 ? kFixedAIVs : num_aiv_cores;
    }

    __aicore__ inline uint32_t stride_m() const {
        return kFixedAIVs != 0 ? (kFixedAIVs * BLOCK_M) : m_stride;
    }

    const uint32_t num_aiv_cores;
    const uint32_t m_stride = num_aiv_cores * BLOCK_M;
    const uint32_t m_begin_idx = aiv_idx * BLOCK_M;
    const uint32_t num_m_blocks_in_core = m_begin_idx < shape_m ? ceil_div(shape_m - m_begin_idx, stride_m()) : 0;

    // Work admission and per-core cursors
    uint32_t num_ready_steps = 0;
    uint32_t step_idx = 0;
    uint32_t prefetch_step_idx = 0;

    __aicore__ MixEpilogue(const MixArgs& args, uint32_t shape_m, uint32_t aiv_idx,
                          uint32_t num_aiv_cores, gm_ptr<float> gm_prenorm, gm_ptr<float> gm_hc_sqr_sum)
        : shape_m(shape_m), aiv_idx(aiv_idx), gm_prenorm(gm_prenorm), gm_hc_sqr_sum(gm_hc_sqr_sum),
          gm_mix_scales(args.scales), gm_mix_bases(args.bases), gm_new_prev_mix(args.new_prev_mix),
          gm_new_post_mix(args.new_post_mix), gm_new_comb_res_mix(args.new_comb_res_mix),
          hc_norm_eps(args.hc_norm_eps), hc_pre_eps(args.hc_pre_eps), hc_post_scale(args.hc_post_scale),
          sinkhorn_eps(args.sinkhorn_eps), num_sinkhorn_iters(args.num_sinkhorn_iters), num_aiv_cores(num_aiv_cores) {}

    __aicore__ inline void load_mix_input_gm2ub(uint32_t m_idx, uint32_t stage_idx) {
#ifdef MHC_REPLAY
        if (!replay->needs(m_idx, BLOCK_M))
            return;
#endif
        const uint32_t actual_m = min(shape_m - m_idx, BLOCK_M);
        asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(kMixInputFlagOffset + stage_idx));
        const uint64_t workspace_m_idx = get_workspace_m_idx<kNumKSplits, BLOCK_M>(m_idx);
        // Keep the per-split UB stride fixed for partial M blocks
        // One descriptor traverses every GEMM split; the other traverses HC statistics
        asc_copy_gm2ub_align(ub_prenorm[stage_idx].ptr(), gm_prenorm.index(workspace_m_idx, 0).ptr(), kNumKSplits,
                             actual_m * SHAPE_N * sizeof(float), 0, 0, false, asc_load_l2_cache_mode::NOTALLOC_KEEP, get_prenorm_split_stride_bytes<SHAPE_N>(),
                             ub_prenorm.shape_n * sizeof(float));
        asc_copy_gm2ub_align(ub_hc_sqr_sum[stage_idx].ptr(), gm_hc_sqr_sum.index(workspace_m_idx, 0).ptr(), kNumKSplits, actual_m * sizeof(float),
                             0, 0, false, asc_load_l2_cache_mode::NOTALLOC_KEEP, get_sqr_sum_split_stride_bytes(), ub_hc_sqr_sum.shape_n * sizeof(float));
        asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(kMixInputFlagOffset + stage_idx));
    }

    __aicore__ inline void prefetch() {
        if (prefetch_step_idx < num_ready_steps and prefetch_step_idx < step_idx + kNumMixInputStages) {
            const uint32_t m_idx = m_begin_idx + prefetch_step_idx * stride_m();
            const uint32_t stage_idx = prefetch_step_idx % kNumMixInputStages;
            load_mix_input_gm2ub(m_idx, stage_idx);
            ++ prefetch_step_idx;
        }
    }

    __aicore__ inline void initialize() {
        if (num_m_blocks_in_core == 0)
            return;
        // Seed the free slots; drain_flags consumes their final notifications
        set_flags<PIPE_V, PIPE_MTE2, kNumMixInputStages, kMixInputFlagOffset>();
        set_flags<PIPE_MTE3, PIPE_V, kNumMixOutputStages, kMixOutputFlagOffset>();
        asc_copy_gm2ub_align(ub_mix_scales.ptr(), gm_mix_scales.ptr(), 1, 3 * sizeof(float), 0, 0, false,
                             asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, 3 * sizeof(float), 3 * sizeof(float));
        asc_copy_gm2ub_align(ub_mix_bases.ptr(), gm_mix_bases.ptr(), 1, SHAPE_N * sizeof(float), 0, 0, false,
                             asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, SHAPE_N * sizeof(float), SHAPE_N * sizeof(float));
        asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(kMixParamsFlag));
    }

    __aicore__ inline bool has_ready_steps() const {
        return step_idx < num_ready_steps;
    }

    // Admit global M blocks; the caller guarantees whole chunks divisible by the AIV core count
    __aicore__ inline void prepare(uint32_t num_m_blocks) {
        num_ready_steps = min(num_ready_steps + num_m_blocks / aivs(), num_m_blocks_in_core);
    }

    __aicore__ inline void step() {
        if (step_idx >= num_ready_steps)
            return;

        const uint32_t stage_idx = step_idx % kNumMixInputStages;
        const uint32_t m_idx = m_begin_idx + step_idx * stride_m();
#ifdef MHC_REPLAY
        // Consume the parameter notification even if this AIV has no live mix tiles.
        if (step_idx == 0)
            asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(kMixParamsFlag));
        if (!replay->needs(m_idx, BLOCK_M)) {
            ++step_idx;
            return;
        }
#endif
        const uint32_t actual_m = min(shape_m - m_idx, BLOCK_M);
        auto *ub_prenorm_stage = ub_prenorm[stage_idx].ptr();
        auto *ub_hc_sqr_sum_stage = ub_hc_sqr_sum[stage_idx].ptr();

        // Reduce Prenorm and HC square sums across K splits
        asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(kMixInputFlagOffset + stage_idx));
        vf_reduce_splits<kNumKSplits, ub_prenorm.shape_n>(ub_prenorm_stage);
        vf_reduce_splits<kNumKSplits, ub_hc_sqr_sum.shape_n>(ub_hc_sqr_sum_stage);

        // Compute pre/post coefficients and Sinkhorn combination weights
        asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(kMixOutputFlagOffset + stage_idx));
#ifndef MHC_REPLAY
        step_idx == 0 ? asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(kMixParamsFlag)) : void();
#endif
        vf_process_mix_coeff<SHAPE_H, SHAPE_N, BLOCK_M, kNumRoutes>(
            ub_prenorm_stage, ub_hc_sqr_sum_stage, ub_mix_scales.ptr(), ub_mix_bases.ptr(),
            ub_new_prev_mix[stage_idx].ptr(), ub_new_post_mix[stage_idx].ptr(), ub_comb_logits.ptr(), ub_new_comb_res_mix[stage_idx].ptr(),
            hc_norm_eps, hc_pre_eps, hc_post_scale, sinkhorn_eps, num_sinkhorn_iters);
        asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(kMixInputFlagOffset + stage_idx));
        asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(kMixOutputFlagOffset + stage_idx));

        // Store all three coefficient arrays
        asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(kMixOutputFlagOffset + stage_idx));
#ifdef MHC_REPLAY
        replay->emit(m_idx, actual_m, [&](uint32_t src, uint32_t dst, uint32_t length) __aicore__ {
            const uint32_t coeff = ((src & ~1u) + (src & 1u) * BLOCK_M) * kNumRoutes;
            const uint32_t count = length * kNumRoutes;
            copy_ub_to_gm(gm_new_prev_mix.index(dst, 0).ptr(), ub_new_prev_mix[stage_idx].ptr() + coeff,
                          1, count, count * sizeof(float), asc_store_l2_cache_mode::NOTALLOC_CLEAN);
            copy_ub_to_gm(gm_new_post_mix.index(dst, 0).ptr(), ub_new_post_mix[stage_idx].ptr() + coeff,
                          1, count, count * sizeof(float), asc_store_l2_cache_mode::NOTALLOC_CLEAN);
            copy_ub_to_gm(gm_new_comb_res_mix.batch(dst).ptr(),
                          ub_new_comb_res_mix[stage_idx].ptr() + src * kNumRoutes * kNumRoutes,
                          1, count * kNumRoutes, count * kNumRoutes * sizeof(float),
                          asc_store_l2_cache_mode::NOTALLOC_CLEAN);
        });
#else
        asc_copy_ub2gm_align(gm_new_prev_mix.index(m_idx, 0).ptr(), ub_new_prev_mix[stage_idx].ptr(), 1,
                             actual_m * kNumRoutes * sizeof(float), asc_store_l2_cache_mode::NOTALLOC_CLEAN,
                             actual_m * kNumRoutes * sizeof(float), actual_m * kNumRoutes * sizeof(float));
        asc_copy_ub2gm_align(gm_new_post_mix.index(m_idx, 0).ptr(), ub_new_post_mix[stage_idx].ptr(), 1,
                             actual_m * kNumRoutes * sizeof(float), asc_store_l2_cache_mode::NOTALLOC_CLEAN,
                             actual_m * kNumRoutes * sizeof(float), actual_m * kNumRoutes * sizeof(float));
        asc_copy_ub2gm_align(gm_new_comb_res_mix.batch(m_idx).ptr(), ub_new_comb_res_mix[stage_idx].ptr(), 1,
                             actual_m * kNumRoutes * kNumRoutes * sizeof(float), asc_store_l2_cache_mode::NOTALLOC_CLEAN,
                             actual_m * kNumRoutes * kNumRoutes * sizeof(float), actual_m * kNumRoutes * kNumRoutes * sizeof(float));
#endif
        asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(kMixOutputFlagOffset + stage_idx));

        ++ step_idx;
    }

    __aicore__ inline void drain() {
        prefetch();
        while (has_ready_steps()) {
            step();
            prefetch();
        }
    }

    __aicore__ inline void drain_flags() {
        if (num_m_blocks_in_core == 0)
            return;
        wait_flags<PIPE_V, PIPE_MTE2, kNumMixInputStages, kMixInputFlagOffset>();
        wait_flags<PIPE_MTE3, PIPE_V, kNumMixOutputStages, kMixOutputFlagOffset>();
    }
};

// Chunk synchronization and insertion order belong to the epilogue
template <
    typename NormQuant, typename Mix, uint32_t BLOCK_H,
    uint32_t kFFTSChunkFlagOffset, uint32_t kNumChunkStages, uint32_t kNormQuantBudgetPerMainStep
>
struct MegaHCEpilogue {
    NormQuant norm_quant;
    Mix mix;
    const uint32_t num_m_blocks_per_chunk;
    uint32_t chunk_stage_idx = 0;
    uint32_t epilogue_budget = 0;

    __aicore__ inline void initialize() {
        mix.initialize();
    }

    __aicore__ inline void prepare() {
        asc_sync_inter_wait(PIPE_MTE2, kFFTSChunkFlagOffset + chunk_stage_idx);
        chunk_stage_idx = (chunk_stage_idx + 1) % kNumChunkStages;

        norm_quant.prepare(num_m_blocks_per_chunk);
        norm_quant.prefetch_all_stages();

        mix.prepare(num_m_blocks_per_chunk);
        mix.prefetch();
    }

    __aicore__ inline void step() {
        mix.step();
        mix.prefetch();

        // Carry unused elements into the next Norm/Quant step
        epilogue_budget += kNormQuantBudgetPerMainStep;
        for (; epilogue_budget >= BLOCK_H; epilogue_budget -= BLOCK_H) {
            norm_quant.step();
            norm_quant.prefetch();
        }
    }

    __aicore__ inline void drain_steps() {
        // Y and statistics are ready before the final Prenorm FIX completes
        asc_sync_inter_wait(PIPE_MTE2, kFFTSChunkFlagOffset + kNumChunkStages);
        norm_quant.prepare(num_m_blocks_per_chunk);
        norm_quant.drain();

        // Mix also needs the final Prenorm partials
        asc_sync_inter_wait(PIPE_MTE2, kFFTSChunkFlagOffset + chunk_stage_idx);
        chunk_stage_idx = (chunk_stage_idx + 1) % kNumChunkStages;
        mix.prepare(num_m_blocks_per_chunk);
        mix.drain();
    }

    __aicore__ inline void drain_flags() {
        mix.drain_flags();
    }
};

} // namespace deep_gemm::mega_mhc

namespace deep_gemm::mega_mhc {

// Pack X into padded NZ; zero inactive token rows
template <uint32_t BLOCK_M, uint32_t BLOCK_H>
__simd_vf__ inline void vf_pack_x_nz(__ubuf__ bfloat16_t* x, __ubuf__ bfloat16_t* x_nz, uint32_t actual_m) {
    constexpr uint32_t VL_b16 = sizeof(vector_bfloat16_t) / sizeof(bfloat16_t);

    static_assert(BLOCK_H == VL_b16);
    const auto mask_b16 = asc_create_mask_b16(PAT_ALL);
    vector_bfloat16_t zero;
    asc_duplicate_scalar(zero, 0);

    for (uint32_t m_idx = 0; m_idx < actual_m; ++ m_idx) {
        vector_bfloat16_t value;
        asc_loadalign_postupdate(value, x, BLOCK_H);
        asc_storealign_postupdate(x_nz, value, BLOCK_M + 1, 1, mask_b16);
    }

    // Zero inactive token rows
    for (uint32_t m_idx = actual_m; m_idx < BLOCK_M; ++ m_idx)
        asc_storealign_postupdate(x_nz, zero, BLOCK_M + 1, 1, mask_b16);
}

// Clear coefficient slots before masked Comb/Post stores
template <uint32_t kNumElements>
__simd_vf__ inline void vf_init_post_coeff(__ubuf__ bfloat16_t* post_coeff) {
    constexpr uint32_t VL_b16 = sizeof(vector_bfloat16_t) / sizeof(bfloat16_t);

    vector_bfloat16_t zero;
    asc_duplicate_scalar(zero, 0);
    const auto mask_b16 = asc_create_mask_b16(PAT_ALL);

    for (uint32_t offset = 0; offset < kNumElements; offset += VL_b16)
        asc_storealign_postupdate(post_coeff, zero, VL_b16, mask_b16);
}

// Pack comb/post coefficients as three BF16 matrices for Post MAD
template <
    uint32_t BLOCK_M, uint32_t kNumRoutes, uint32_t kPostMadM, uint32_t kPostMadK,
    uint32_t kPostMadResidualK, uint32_t kNumFP32toBF16Splits
>
__simd_vf__ inline void vf_prepare_post_coeff(__ubuf__ float* comb, __ubuf__ float* post, __ubuf__ bfloat16_t* post_coeff) {
    constexpr uint32_t VL_b16 = sizeof(vector_bfloat16_t) / sizeof(bfloat16_t);
    constexpr uint32_t VL_b32 = sizeof(vector_float) / sizeof(float);

    static_assert(kNumFP32toBF16Splits == 3);
    constexpr uint32_t kNumTokensPerPostMad = kPostMadM / kNumRoutes;
    constexpr uint32_t kNumPostMadsPerMBlock = BLOCK_M / kNumTokensPerPostMad;
    constexpr uint32_t kNumCoeffElementsPerSplit = kPostMadM * kPostMadK;
    constexpr uint32_t kNumCoeffVectors = kPostMadM * kPostMadResidualK / VL_b16;

    // Coefficient packing uses four routes and BF16 M16/K16 fractals
    static_assert(kNumRoutes == 4 && kPostMadM == FRAC_MN && kPostMadResidualK == get_frac_k<bfloat16_t>());
    // Post K32 holds this MAD's four-token residuals in K16, then this AIV's X rows in K16
    // Each AIV uses the first BLOCK_M rows of its own X fractal
    static_assert(kPostMadK == 2 * kPostMadResidualK && BLOCK_M <= kPostMadResidualK);

    const auto mask_b16 = asc_create_mask_b16(PAT_ALL);
    const auto mask_b32 = asc_create_mask_b32(PAT_ALL);

    vector_int16_t lane_idx_b16;
    asc_arange(lane_idx_b16, int16_t(0));
    auto lane_idx = reinterpret_cast<vector_uint16_t&>(lane_idx_b16);

    vector_uint16_t row_idx, col_idx;
    vector_uint16_t token_idx, col_group_idx;
    vector_uint16_t route_mask, residual_k_mask;
    vector_uint16_t input_route_idx, output_route_idx;
    vector_uint16_t comb_src_idx, comb_row_offset;
    vector_uint16_t comb_cast_idx, post_cast_idx, post_col_offset;

    // First index: Comb or Post; second index: vector within the K16 half
    vector_uint16_t coeff_indices[2][kNumCoeffVectors];
    vector_bool coeff_masks_b16[2][kNumCoeffVectors];

    // First 8 rows: row_idx = lane // 16 = 4 * token_idx + output_route_idx, col_idx = lane % 16
    asc_duplicate_scalar(route_mask, uint16_t(kNumRoutes - 1), mask_b16);
    asc_duplicate_scalar(residual_k_mask, uint16_t(kPostMadResidualK - 1), mask_b16);
    asc_shiftright_scalar(row_idx, lane_idx, uint16_t(4), mask_b16);
    asc_and(col_idx, lane_idx, residual_k_mask, mask_b16);
    asc_shiftright_scalar(token_idx, row_idx, uint16_t(2), mask_b16);
    asc_shiftright_scalar(col_group_idx, col_idx, uint16_t(2), mask_b16);
    asc_and(input_route_idx, col_idx, route_mask, mask_b16);
    asc_and(output_route_idx, row_idx, route_mask, mask_b16);

    // Comb source layout: [token, input route, output route]
    asc_shiftleft_scalar(comb_src_idx, token_idx, uint16_t(4), mask_b16);
    asc_shiftleft_scalar(comb_row_offset, input_route_idx, uint16_t(2), mask_b16);
    asc_add(comb_src_idx, comb_src_idx, comb_row_offset, mask_b16);
    asc_add(comb_src_idx, comb_src_idx, output_route_idx, mask_b16);

    // FP32-to-BF16 cast: [c0, c1, ...] -> [c0, _, c1, _, ...]; gather indices count BF16 lanes
    asc_shiftleft_scalar(comb_cast_idx, comb_src_idx, uint16_t(1), mask_b16);
    asc_shiftleft_scalar(post_cast_idx, row_idx, uint16_t(1), mask_b16);

    // Post [token, output route] selects the X column belonging to this token
    asc_sub(post_col_offset, col_idx, token_idx, mask_b16);

    // For vector v: row = 8 * v + lane // 16, col = lane % 16, token = row // 4
    // Comb index = 2 * (16 * token + 4 * (col % 4) + row % 4), active when col // 4 == token
    // Post index = 2 * row, active when col == 4 * post_mad_idx + token in the X half
    #pragma unroll
    for (uint32_t vector_idx = 0; vector_idx < kNumCoeffVectors; ++ vector_idx) {
        vector_uint16_t vector_token_idx;
        asc_add_scalar(vector_token_idx, token_idx, uint16_t(vector_idx * kNumTokensPerPostMad / kNumCoeffVectors), mask_b16);
        asc_eq(coeff_masks_b16[0][vector_idx], col_group_idx, vector_token_idx, mask_b16);
        asc_add_scalar(coeff_indices[0][vector_idx], comb_cast_idx, uint16_t(vector_idx * VL_b32), mask_b16);
        asc_add_scalar(coeff_indices[1][vector_idx], post_cast_idx, uint16_t(vector_idx * kPostMadM), mask_b16);
    }

    __ubuf__ float* coeff_src[2] = {comb, post};
    #pragma unroll 1
    for (uint32_t post_mad_idx = 0; post_mad_idx < kNumPostMadsPerMBlock; ++ post_mad_idx) {
        #pragma unroll
        for (uint32_t vector_idx = 0; vector_idx < kNumCoeffVectors; ++ vector_idx)
            asc_eq_scalar(coeff_masks_b16[1][vector_idx], post_col_offset,
                          uint16_t(post_mad_idx * kNumTokensPerPostMad + vector_idx * kNumTokensPerPostMad / kNumCoeffVectors), mask_b16);

        #pragma unroll
        for (uint32_t coeff_idx = 0; coeff_idx < 2; ++ coeff_idx) {
            vector_float remainder;
            vector_bfloat16_t coeff_bf16[kNumFP32toBF16Splits];
            asc_loadalign_postupdate(remainder, coeff_src[coeff_idx],
                                     kNumTokensPerPostMad * kNumRoutes * (coeff_idx == 0 ? kNumRoutes : 1));

            // Each split rounds the remainder left by the preceding split
            #pragma unroll
            for (uint32_t split_idx = 0; split_idx < kNumFP32toBF16Splits; ++ split_idx) {
                asc_float2bfloat16_rn_sat(coeff_bf16[split_idx], remainder, mask_b32);
                if (split_idx + 1 < kNumFP32toBF16Splits) {
                    vector_float coeff_fp32;
                    asc_bfloat162float(coeff_fp32, coeff_bf16[split_idx], mask_b16);
                    asc_sub(remainder, remainder, coeff_fp32, mask_b32);
                }
            }

            // Gather each split into the masked Comb or Post half
            #pragma unroll
            for (uint32_t split_idx = 0; split_idx < kNumFP32toBF16Splits; ++ split_idx) {
                auto* dst = post_coeff + (post_mad_idx * kNumFP32toBF16Splits + split_idx) * kNumCoeffElementsPerSplit +
                            coeff_idx * kPostMadM * kPostMadResidualK;
                #pragma unroll
                for (uint32_t vector_idx = 0; vector_idx < kNumCoeffVectors; ++ vector_idx) {
                    vector_bfloat16_t coeff;
                    asc_gather(coeff, coeff_bf16[split_idx], coeff_indices[coeff_idx][vector_idx]);
                    asc_storealign_postupdate(dst, coeff, VL_b16, coeff_masks_b16[coeff_idx][vector_idx]);
                }
            }
        }
    }
}

// BF16 Post output -> FP32 NZ, with one padding row per fractal column
template <uint32_t BLOCK_M, uint32_t BLOCK_H, uint32_t kNumRoutes>
__simd_vf__ inline void vf_cast_new_residual_nz(__ubuf__ bfloat16_t* new_residual, __ubuf__ float* new_residual_nz,
                                                uint32_t actual_m) {
    constexpr uint32_t VL_b32 = sizeof(vector_float) / sizeof(float);

    static_assert(kNumRoutes == 4);
    static_assert(BLOCK_H == 2 * VL_b32);

    constexpr uint32_t FRAC_K = get_frac_k<float>();
    constexpr uint32_t kNumHVectors = BLOCK_H / VL_b32;
    constexpr uint32_t kNZMStride = BLOCK_M + 1;

    const auto mask_b16 = asc_create_mask_b16(PAT_ALL);
    const auto mask_b32 = asc_create_mask_b32(PAT_ALL);

    #pragma unroll 1
    for (uint32_t m_idx = 0; m_idx < actual_m; ++ m_idx) {
        vector_bfloat16_t residual_bf16[kNumRoutes][kNumHVectors];
        vector_float residual_fp32[kNumRoutes][kNumHVectors];

        // Load and cast each route to FP32
        #pragma unroll
        for (uint32_t route_idx = 0; route_idx < kNumRoutes; ++ route_idx) {
            #pragma unroll
            for (uint32_t vector_idx = 0; vector_idx < kNumHVectors; ++ vector_idx)
                asc_loadalign_unpack_postupdate(residual_bf16[route_idx][vector_idx], new_residual, VL_b32);

            #pragma unroll
            for (uint32_t vector_idx = 0; vector_idx < kNumHVectors; ++ vector_idx)
                asc_bfloat162float(residual_fp32[route_idx][vector_idx], residual_bf16[route_idx][vector_idx], mask_b16);
        }

        // [token, route, H] -> [route, H8, token (padded), h8]
        auto* dst = new_residual_nz + m_idx * FRAC_K;
        #pragma unroll
        for (uint32_t route_idx = 0; route_idx < kNumRoutes; ++ route_idx) {
            #pragma unroll
            for (uint32_t vector_idx = 0; vector_idx < kNumHVectors; ++ vector_idx)
                asc_storealign(dst + (route_idx * kNumHVectors + vector_idx) * VL_b32 * kNZMStride,
                               residual_fp32[route_idx][vector_idx], kNZMStride, 0, mask_b32);
        }
    }
}

// PreApply from FP32 NZ: write BF16 Y and accumulate HC/RMS square sums for valid rows
template <uint32_t BLOCK_M, uint32_t BLOCK_H, uint32_t kNumRoutes>
__simd_vf__ inline void vf_preapply_sqr_sum_from_nz(__ubuf__ float* new_residual_nz, __ubuf__ float* hc_sqr_sum,
                                                    __ubuf__ float* shifted_prev_mix, __ubuf__ bfloat16_t* y_bf16,
                                                    __ubuf__ float* rms_sqr_sum, uint32_t actual_m, const bool is_first_h_block) {
    constexpr uint32_t VL_b32 = sizeof(vector_float) / sizeof(float);

    constexpr uint32_t FRAC_K = get_frac_k<float>();
    constexpr uint32_t kNumRowsPerVector = VL_b32 / FRAC_K;
    constexpr uint32_t kNZKStride = (BLOCK_M + 1) * FRAC_K;
    constexpr uint32_t kNZRouteStride = BLOCK_H / FRAC_K * kNZKStride;
    static_assert(kNumRoutes == 4 && FRAC_K == 8 && (BLOCK_M == kNumRowsPerVector || BLOCK_M == 2 * kNumRowsPerVector));

    const auto mask_b32 = asc_create_mask_b32(PAT_ALL);
    const auto mask_b16 = asc_create_mask_b16(PAT_ALL);

    // Broadcast [token, route] -> [token, h8]: [t0_r x8, t1_r x8, ...], with t0 at m_idx
    // pre_coeff_idx = (m_idx + lane // 8) * 4 + route_idx
    vector_int32_t lane_idx_b32, pre_base_idx;
    asc_arange(lane_idx_b32, 0);
    asc_shiftright_scalar(pre_base_idx, lane_idx_b32, __builtin_ctz(FRAC_K), mask_b32);
    asc_shiftleft_scalar(pre_base_idx, pre_base_idx, __builtin_ctz(kNumRoutes), mask_b32);
    vector_float pre_coeff_all;
    asc_loadalign(pre_coeff_all, shifted_prev_mix);

    // Gather [H8 half, token, h8] into [token, h16] after packing the even BF16 cast lanes
    // y_nd_idx = (lane // 16) * 8 + lane % 8 + ((lane % 16) // 8) * 64
    vector_int16_t lane_idx_b16;
    vector_int16_t h_lane_idx, h_half_offset;
    vector_int16_t m_offset, y_nd_idx;
    vector_int16_t frac_k_mask, h_half_mask;
    asc_arange(lane_idx_b16, 0);
    asc_duplicate_scalar(frac_k_mask, int16_t(FRAC_K - 1), mask_b16);
    asc_duplicate_scalar(h_half_mask, int16_t(FRAC_K), mask_b16);
    asc_and(h_lane_idx, lane_idx_b16, frac_k_mask, mask_b16);
    asc_shiftright_scalar(m_offset, lane_idx_b16, __builtin_ctz(2 * FRAC_K), mask_b16);
    asc_shiftleft_scalar(m_offset, m_offset, __builtin_ctz(FRAC_K), mask_b16);
    asc_and(h_half_offset, lane_idx_b16, h_half_mask, mask_b16);
    asc_shiftleft_scalar(h_half_offset, h_half_offset, __builtin_ctz(kNumRowsPerVector), mask_b16);
    asc_add(y_nd_idx, m_offset, h_lane_idx, mask_b16);
    asc_add(y_nd_idx, y_nd_idx, h_half_offset, mask_b16);

    #pragma unroll
    for (uint32_t m_idx = 0; m_idx < BLOCK_M; m_idx += kNumRowsPerVector) {
        if (m_idx >= actual_m)
            continue;
        uint32_t num_rows = min(kNumRowsPerVector, actual_m - m_idx);
        uint32_t num_y_values = num_rows * 2 * FRAC_K;
        const auto row_mask_b32 = asc_update_mask_b32(num_rows);
        const auto y_mask_b16 = asc_update_mask_b16(num_y_values);

        vector_float pre_coeff[kNumRoutes];
        #pragma unroll
        for (uint32_t route_idx = 0; route_idx < kNumRoutes; ++ route_idx) {
            vector_int32_t pre_coeff_idx;
            asc_add_scalar(pre_coeff_idx, pre_base_idx, int32_t(m_idx * kNumRoutes + route_idx), mask_b32);
            asc_gather(pre_coeff[route_idx], pre_coeff_all, reinterpret_cast<vector_uint32_t&>(pre_coeff_idx));
        }

        vector_float hc_sqr_sum0, hc_sqr_sum1;
        vector_float rms_sqr_sum0, rms_sqr_sum1;
        asc_duplicate_scalar(hc_sqr_sum0, 0.0f, mask_b32);
        asc_duplicate_scalar(hc_sqr_sum1, 0.0f, mask_b32);
        asc_duplicate_scalar(rms_sqr_sum0, 0.0f, mask_b32);
        asc_duplicate_scalar(rms_sqr_sum1, 0.0f, mask_b32);

        auto* y_bf16_ptr = y_bf16 + m_idx * BLOCK_H;
        #pragma unroll 1
        for (uint32_t h_idx = 0; h_idx < BLOCK_H; h_idx += 2 * FRAC_K) {
            // Load two H8 fragments for every route
            vector_float new_residual[kNumRoutes][2];
            #pragma unroll
            for (uint32_t route_idx = 0; route_idx < kNumRoutes; ++ route_idx) {
                auto* new_residual_ptr = new_residual_nz + route_idx * kNZRouteStride + (h_idx / FRAC_K) * kNZKStride + m_idx * FRAC_K;
                #pragma unroll
                for (uint32_t h_frac_idx = 0; h_frac_idx < 2; ++ h_frac_idx)
                    asc_loadalign(new_residual[route_idx][h_frac_idx], new_residual_ptr + h_frac_idx * kNZKStride);
            }

            // Independent route-parity chains preserve the reduction order
            #pragma unroll
            for (uint32_t h_frac_idx = 0; h_frac_idx < 2; ++ h_frac_idx) {
                #pragma unroll
                for (uint32_t route_idx = 0; route_idx < kNumRoutes; ++ route_idx) {
                    if (route_idx % 2 == 0)
                        asc_mula(hc_sqr_sum0, new_residual[route_idx][h_frac_idx], new_residual[route_idx][h_frac_idx], mask_b32);
                    else
                        asc_mula(hc_sqr_sum1, new_residual[route_idx][h_frac_idx], new_residual[route_idx][h_frac_idx], mask_b32);
                }
            }

            // Explicit named accumulators: nested unrolled updates to y[h_frac_idx]
            // lost the middle two route FMAs in this toolchain's generated VF
            vector_float y0, y1;
            asc_mul(y0, new_residual[0][0], pre_coeff[0], mask_b32);
            asc_mul(y1, new_residual[0][1], pre_coeff[0], mask_b32);
            #pragma unroll
            for (uint32_t route_idx = 1; route_idx < kNumRoutes; ++ route_idx) {
                asc_mula(y0, new_residual[route_idx][0], pre_coeff[route_idx], mask_b32);
                asc_mula(y1, new_residual[route_idx][1], pre_coeff[route_idx], mask_b32);
            }

            vector_bfloat16_t y_bf16_0, y_bf16_1;
            asc_float2bfloat16_rn_sat(y_bf16_0, y0, mask_b16);
            asc_float2bfloat16_rn_sat(y_bf16_1, y1, mask_b16);

            // RMS must observe the same BF16-rounded y that is written to GM
            asc_bfloat162float(y0, y_bf16_0, mask_b16);
            asc_bfloat162float(y1, y_bf16_1, mask_b16);
            asc_mula(rms_sqr_sum0, y0, y0, mask_b32);
            asc_mula(rms_sqr_sum1, y1, y1, mask_b32);

            // BF16 casts are [t0_h0, _, ...] and [t0_h8, _, ...], with t0/h0 at m_idx/h_idx
            // Deinterleave: y_packed = [t0_h0..7, ..., t7_h0..7, t0_h8..15, ..., t7_h8..15]
            vector_bfloat16_t y_packed, unused;
            asc_deintlv(y_packed, unused, y_bf16_0, y_bf16_1);

            // y_nd = [t0_h0..15, t1_h0..15, ...]; store each H16 fragment in its token row
            vector_bfloat16_t y_nd;
            asc_gather(y_nd, y_packed, reinterpret_cast<vector_uint16_t&>(y_nd_idx));
            asc_storealign_postupdate(y_bf16_ptr, y_nd, BLOCK_H / (2 * FRAC_K), 1, y_mask_b16);
        }

        // Reduce H8 lanes to one square sum per token
        vector_float hc_sqr_sum_reduced, rms_sqr_sum_reduced;
        asc_add(hc_sqr_sum0, hc_sqr_sum0, hc_sqr_sum1, mask_b32);
        asc_add(rms_sqr_sum0, rms_sqr_sum0, rms_sqr_sum1, mask_b32);
        asc_reduce_sum_datablock(hc_sqr_sum_reduced, hc_sqr_sum0, mask_b32);
        asc_reduce_sum_datablock(rms_sqr_sum_reduced, rms_sqr_sum0, mask_b32);

        // Accumulate previous H-block square sums
        if (!is_first_h_block) {
            vector_float previous_hc_sqr_sum, previous_rms_sqr_sum;
            asc_loadalign(previous_hc_sqr_sum, hc_sqr_sum + m_idx);
            asc_loadalign(previous_rms_sqr_sum, rms_sqr_sum + m_idx);
            asc_add(hc_sqr_sum_reduced, hc_sqr_sum_reduced, previous_hc_sqr_sum, row_mask_b32);
            asc_add(rms_sqr_sum_reduced, rms_sqr_sum_reduced, previous_rms_sqr_sum, row_mask_b32);
        }

        asc_storealign(hc_sqr_sum + m_idx, hc_sqr_sum_reduced, row_mask_b32);
        asc_storealign(rms_sqr_sum + m_idx, rms_sqr_sum_reduced, row_mask_b32);
    }
}

} // namespace deep_gemm::mega_mhc

namespace deep_gemm::mega_mhc {

using namespace layout::mega_mhc;

template <typename T, uint32_t Rows, uint32_t Columns, pto::TLoadL2Hint Hint>
__aicore__ inline void load_matrix(uintptr_t address, __gm__ T* data, uint32_t rows, uint32_t stride) {
    using Mat = pto::Tile<pto::TileType::Mat, T, Rows, Columns, pto::BLayout::ColMajor,
                          pto::DYNAMIC, Columns, pto::SLayout::RowMajor, 512>;
    using Shape = pto::Shape<1, 1, 1, pto::DYNAMIC, Columns>;
    using Stride = pto::Stride<1, 1, 1, pto::DYNAMIC, 1>;
    Mat tile(rows);
    pto::TASSIGN(tile, address);
    pto::GlobalTensor<T, Shape, Stride> global(data, Shape(rows), Stride(stride));
    pto::TLOAD<Hint>(tile, global);
}

template <bool Left, Major Layout, typename T, uint32_t SrcMN, uint32_t SrcK, uint32_t DstMN, uint32_t DstK>
__aicore__ inline void extract_operand(uintptr_t dest, uintptr_t source, uint32_t rows, uint32_t mn, uint32_t k) {
    constexpr bool nz = Left == (Layout == Major::K);
    constexpr auto order = nz ? pto::BLayout::ColMajor : pto::BLayout::RowMajor;
    constexpr auto fractal = nz ? pto::SLayout::RowMajor : pto::SLayout::ColMajor;
    constexpr auto m = Left ? SrcMN : SrcK;
    constexpr auto n = Left ? SrcK : SrcMN;
    using Mat = pto::Tile<pto::TileType::Mat, T, m, n, order, m, n, fractal, 512>;
    using LeftTile = pto::TileLeftCompact<T, DstMN, DstK, pto::DYNAMIC, DstK>;
    using RightTile = pto::TileRightCompact<T, DstK, DstMN, DstK, pto::DYNAMIC>;
    using Operand = std::conditional_t<Left, LeftTile, RightTile>;
    Mat input;
    Operand output(rows);
    pto::TASSIGN(input, source);
    pto::TASSIGN(output, dest);
    pto::TEXTRACT(output, input, Left ? mn : k, Left ? k : mn);
}

template <typename T, uint32_t M, uint32_t N, uint32_t K, pto::AccPhase Phase>
__aicore__ inline void multiply(uintptr_t dest, uintptr_t left, uintptr_t right, uint32_t rows, bool init) {
    pto::TileLeftCompact<T, M, K, pto::DYNAMIC, K> a(rows);
    constexpr uint32_t padded_columns = aligned(N, FRAC_MN);
    pto::TileRightCompact<T, K, padded_columns, K, N> b;
    pto::TileAccCompact<float, M, padded_columns, pto::DYNAMIC, N> c(rows);
    pto::TASSIGN(a, left);
    pto::TASSIGN(b, right);
    pto::TASSIGN(c, dest);
    if (init)
        pto::TMATMUL<Phase>(c, a, b);
    else
        pto::TMATMUL_ACC<Phase>(c, c, a, b);
}

template <uint32_t M, uint32_t N>
__aicore__ inline void write_prenorm(__gm__ float* dest, uintptr_t source, uint32_t rows) {
    constexpr uint32_t padded_columns = aligned(N, FRAC_MN);
    using Acc = pto::TileAccCompact<float, M, padded_columns, pto::DYNAMIC, N>;
    using Shape = pto::Shape<1, 1, 1, pto::DYNAMIC, N>;
    using Stride = pto::Stride<1, 1, 1, N, 1>;
    Acc acc(rows);
    pto::TASSIGN(acc, source);
    pto::GlobalTensor<float, Shape, Stride> global(dest, Shape(rows), Stride());
    pto::TSTORE<pto::TStoreL2Hint::NormalFirstVictim, pto::STPhase::Final>(global, acc);
}

template <uint32_t M, uint32_t N>
__aicore__ inline void send_post_result(uintptr_t dest, uintptr_t source, uint32_t lane) {
    using Vec = pto::Tile<pto::TileType::Vec, bfloat16_t, M, N, pto::BLayout::RowMajor>;
    using Acc = pto::TileAcc<float, M, N>;
    Vec ub;
    Acc acc;
    pto::TASSIGN(ub, dest);
    pto::TASSIGN(acc, source);
    if (lane == 0)
        pto::TMOV<pto::STPhase::Final, Vec, Acc, pto::AccToVecMode::SingleModeVec0>(ub, acc);
    else
        pto::TMOV<pto::STPhase::Final, Vec, Acc, pto::AccToVecMode::SingleModeVec1>(ub, acc);
}


template <
    uint32_t SHAPE_K, uint32_t NORM_BLOCK_H, uint32_t kNumL1CoeffStages,
    bool kIsSFRowMajor = false, bool kStoreBF16 = true, bool kStoreFP8 = true,
    uint32_t kEpilogueBlockM = 16, bool kMixOnTailAIVs = false,
    uint32_t BLOCK_M = layout::mega_mhc::BLOCK_M, bool kSplitNormQuant = false, bool kFullMBlocks = false,
    uint32_t kFixedWorkers = 0
>
__aicore__ __attribute__((always_inline)) inline void mega_mhc_kernel(
    const KernelArgs& args, uint32_t worker, uint32_t lane, uint32_t workers
) {
    static_assert(BLOCK_M == 16 or BLOCK_M == 32);
    static_assert(kEpilogueBlockM == 8 or kEpilogueBlockM == 16);
    constexpr uint32_t SUB_BLOCK_M = BLOCK_M / kNumSubAIVs;
    static_assert(kStoreBF16 or kStoreFP8);
    asc_init();
    const auto &gm_residual = args.gm_residual, &gm_layer_input = args.gm_layer_input;
    const auto &gm_fn = args.gm_fn, &gm_shifted_prev_mix = args.gm_shifted_prev_mix,
               &gm_post_mix = args.gm_post_mix, &gm_comb_res_mix = args.gm_comb_res_mix;
    const auto& workspace = args.workspace;
    const auto& norm_args = args.norm_args;
    const auto& mix_args = args.mix_args;
    const uint32_t shape_m = norm_args.shape_m;

    constexpr uint32_t SHAPE_H = SHAPE_K / kNumRoutes;
    static_assert(NORM_BLOCK_H > 0 and SHAPE_H % NORM_BLOCK_H == 0 and NORM_BLOCK_H % BLOCK_H == 0);
    constexpr uint32_t kHiddenPerSplit = SHAPE_H / kNumKSplits;
    static_assert(SHAPE_K % (kNumKSplits * BLOCK_K) == 0);

    // Post MAD geometry
    //                           [ residual (16x128) ]
    // [comb | post] (16x32)  *  [     X    (16x128) ]  =  new_residual (16x128)
    // Residual: 4 tokens x 4 routes; post selects 4 of 16 X tokens
    constexpr uint32_t kPostFracK = get_frac_k<bfloat16_t>();
    constexpr uint32_t kNumTokensPerPostMad = FRAC_MN / kNumRoutes;
    constexpr uint32_t kNumPostMadsPerBlock = BLOCK_M / kNumTokensPerPostMad;
    constexpr uint32_t kPostMadM = kNumTokensPerPostMad * kNumRoutes;
    constexpr uint32_t kPostMadN = BLOCK_H;
    constexpr uint32_t kPostMadResidualK = aligned(kNumTokensPerPostMad * kNumRoutes, kPostFracK);
    constexpr uint32_t kPostMadXK = aligned(SUB_BLOCK_M, kPostFracK);
    constexpr uint32_t kPostMadK = kPostMadResidualK + kPostMadXK;

    // Prenorm MAD geometry
    constexpr uint32_t kPrenormMadM = BLOCK_M;
    constexpr uint32_t kPrenormMadN = kNumHCOutputs;
    constexpr uint32_t kPrenormMadK = MAD_K;
    constexpr uint32_t kNumPrenormMadsPerBlock = BLOCK_K / kPrenormMadK;

    // Post L0C -> UB -> VF; each AIV casts two FIXPIPE outputs to FP32 NZ at a time
    constexpr uint32_t kNumPostFixesPerVF = 2;
    constexpr uint32_t kPostVFBlockM = kNumPostFixesPerVF * kNumTokensPerPostMad;
    constexpr uint32_t kNumPostVFBlocks = SUB_BLOCK_M / kPostVFBlockM;
    static_assert(SUB_BLOCK_M % kPostVFBlockM == 0);

    // split-k cross-core storage stages
    const uint32_t eff_workers = kFixedWorkers != 0 ? kFixedWorkers : workers;
    const uint32_t aic_cores_per_split = eff_workers / kNumKSplits;
    const uint32_t aiv_cores = eff_workers * kNumSubAIVs;
    const uint32_t tokens_per_chunk = kNumTokensPerAIC * aic_cores_per_split;
    const uint32_t m_blocks_per_chunk = tokens_per_chunk / BLOCK_M;
    constexpr uint32_t kNumPrenormL0CStages = kNumTokensPerAIC / BLOCK_M;

    // post buffers and stages
    constexpr uint32_t kNumL1ResidualStages = 5;
    static_assert(kNumL1CoeffStages > 0 and kNumL1CoeffStages <= kNumPrenormL0CStages);
    constexpr uint32_t kNumL1XStages = 4;
    constexpr l1_ptr<bfloat16_t, Major::K>  l1_coeff{kNumPostMadsPerBlock * kPostMadM, kNumFP32toBF16Splits * kPostMadK};
    constexpr l1_ptr<bfloat16_t, Major::MN> l1_residual{BLOCK_H, BLOCK_M * kNumRoutes, l1_coeff.offset(kNumL1CoeffStages)};
    constexpr l1_ptr<bfloat16_t, Major::MN> l1_x{BLOCK_H, kNumSubAIVs * kPostMadXK, l1_residual.offset(kNumL1ResidualStages)};
    constexpr ub_ptr<bfloat16_t> ub_new_residual{SUB_BLOCK_M, BLOCK_K};

    // prenorm buffers and stages
    constexpr uint32_t kNumL1NewResidualStages = 1;
    constexpr uint32_t kNumUBNewResidualStages = 2;
    constexpr uint32_t kNumMaxL1FNStages = BLOCK_M == 32 and kMixOnTailAIVs ? 3 : (BLOCK_M == 16 ? 2 : 1);
    // Separate Post reads and NewResidual writes across L1 banks when Post fits in the first bank
    constexpr l1_ptr<float> l1_new_residual{BLOCK_M, BLOCK_K, (l1_x.offset(kNumL1XStages) < L1SizeBytes / 2 ? L1SizeBytes / 2 : l1_x.offset(kNumL1XStages))};
    constexpr l1_ptr<float> l1_fn{BLOCK_N, BLOCK_K, l1_new_residual.offset(kNumL1NewResidualStages)};

    static_assert(l1_fn.offset(1) <= L1SizeBytes);
    // Cap FN prefetch depth by the L1 space left after Post and NewResidual
    constexpr uint32_t kNumL1FNStagesByCapacity = (L1SizeBytes - l1_fn.addr) / l1_fn.size_per_stage();
    constexpr uint32_t kNumL1FNStages = kNumMaxL1FNStages < kNumL1FNStagesByCapacity ? kNumMaxL1FNStages : kNumL1FNStagesByCapacity;
    static_assert(l1_fn.offset(kNumL1FNStages) <= L1SizeBytes);

    // Shared buffer notifications
    constexpr uint32_t kIntraL1NewResidualFlagOffset = 0;
    constexpr uint32_t kIntraL1XFlagOffset = kIntraL1NewResidualFlagOffset + kNumL1NewResidualStages;
    constexpr uint32_t kIntraUBNewResidualFlagOffset = kIntraL1XFlagOffset + kNumL1XStages;
    constexpr uint32_t kIntraPrenormFlagOffset = kIntraUBNewResidualFlagOffset + kNumPostVFBlocks * kNumUBNewResidualStages;
#if defined(MHC_PREFILL_REUSE) || defined(MHC_PREFILL_GATE)
    static_assert(kIntraPrenormFlagOffset + kNumChunkStages <= 11);
#else
    static_assert(kIntraPrenormFlagOffset + kNumChunkStages <= 16);
#endif

    // Workspace for Prenorm partials and HC/RMS square sums
    const MegaHCWorkspaceLayout<kNumHCOutputs, kNumKSplits> workspace_layout(shape_m);
    const gm_ptr<float> gm_prenorm(kNumHCOutputs, reinterpret_cast<uintptr_t>(workspace_layout.prenorm.get_ptr(workspace)));
    const gm_ptr<float> gm_sqr_sum(1, reinterpret_cast<uintptr_t>(workspace_layout.hc_sqr_sum.get_ptr(workspace)));
    const gm_ptr<float> gm_rms_sqr_sum(1, reinterpret_cast<uintptr_t>(workspace_layout.rms_sqr_sum.get_ptr(workspace)));

    // Keep the same token capacity per chunk for either M tile
    const uint32_t k_split_idx = worker / aic_cores_per_split;
    const uint32_t core_idx_in_k_split = worker % aic_cores_per_split;
    const uint32_t h_begin_idx = k_split_idx * kHiddenPerSplit;
    const uint32_t h_end_idx = h_begin_idx + kHiddenPerSplit;
    const uint32_t num_m_blocks = ceil_div(shape_m, BLOCK_M);

    // AIC: seed free events, produce Post results and accumulate resident Prenorm blocks
    if DG_IS_AIC {
        // Stage counts and storage shapes
        constexpr uint32_t kNumPostL0AStages = 4;
        constexpr uint32_t kNumPostL0BStages = 4;
        constexpr uint32_t kNumPostL0CStages = 2;
        constexpr uint32_t kNumPrenormL0AStages = 4;
        constexpr uint32_t kNumFNMadSlicesPerPostL0BStage = ceil_div(kPostMadN * kPostMadK * sizeof(bfloat16_t), BLOCK_N * kPrenormMadK * sizeof(float));

        // Post aliases the upper FN L0B slices; L0A and L0C regions are disjoint
        constexpr l0a_ptr<float> l0a_new_residual{kPrenormMadM, kPrenormMadK};
        constexpr l0a_ptr<bfloat16_t> l0a_coeff{kPostMadM, kNumFP32toBF16Splits * kPostMadK, l0a_new_residual.offset(kNumPrenormL0AStages)};
        constexpr l0b_ptr<float> l0b_fn{BLOCK_N, kPrenormMadK};
        constexpr l0b_ptr<bfloat16_t> l0b_residual_x{kPostMadN, kPostMadK, l0b_fn.offset(kNumPrenormMadsPerBlock - kNumPostL0BStages * kNumFNMadSlicesPerPostL0BStage)};
        constexpr l0c_ptr<float> l0c_prenorm{kPrenormMadM, BLOCK_N};
        constexpr l0c_ptr<float> l0c_new_residual{kPostMadM, kPostMadN, l0c_prenorm.offset(kNumPrenormL0CStages)};

        // Local buffer IDs
        constexpr uint32_t kL1FNBufOffset = 0;
        constexpr uint32_t kL1ResidualBufOffset = kL1FNBufOffset + kNumL1FNStages;
        constexpr uint32_t kL0APrenormBufOffset = kL1ResidualBufOffset + kNumL1ResidualStages;
        constexpr uint32_t kL0BPostBufOffset = kL0APrenormBufOffset + kNumPrenormL0AStages;
        // Post L0A and L0B advance together and share each buffer handoff
        static_assert(kNumPostL0AStages == kNumPostL0BStages);
        constexpr uint32_t kL0APostCoeffBufOffset = kL0BPostBufOffset;

        // Resource boundaries
        constexpr uint32_t kBufEndOffset = kL0BPostBufOffset + kNumPostL0BStages;

        // Storage and synchronization constraints
        static_assert(kBufEndOffset <= 32);
        static_assert(l0a_coeff.offset(kNumPostL0AStages) <= L0ASizeBytes and l0b_residual_x.offset(kNumPostL0BStages) <= L0BSizeBytes);
        static_assert(l0c_new_residual.offset(kNumPostL0CStages) <= L0CSizeBytes);

        // AIC consumer stages: L1, Post L0, Prenorm L0 and the AIV output handoff
        uint32_t l1_fn_stage_idx = 0;
        uint32_t l1_residual_stage_idx = 0;
        uint32_t l1_x_stage_idx = 0;
        uint32_t l1_new_residual_stage_idx = 0;
        uint32_t post_l0a_stage_idx = 0;
        uint32_t post_l0b_stage_idx = 0;
        uint32_t post_l0c_stage_idx = 0;
        uint32_t prenorm_l0a_stage_idx = 0;
        uint32_t ub_new_residual_stage_idx = 0;

        // AIC prefetch stages and M/H positions
        uint32_t l1_fn_prefetch_stage_idx = 0;
        uint32_t l1_residual_prefetch_stage_idx = 0;
        uint32_t prefetch_fn_m_block_idx = core_idx_in_k_split;
        uint32_t prefetch_fn_h_idx = h_begin_idx;
        uint32_t prefetch_residual_m_block_idx = core_idx_in_k_split;
        uint32_t prefetch_residual_h_idx = h_begin_idx;

        asc_set_mmad_direction_n();
        asc_enable_hf32();
        asc_enable_hf32_trans(0);

        fill_l1(l1_residual.ptr<int16_t>(), int16_t(0), 1, l1_residual.size_per_stage() * kNumL1ResidualStages / kDataBlockBytes, 0);
        fill_l1(l1_x.ptr<int16_t>(), int16_t(0), 1, l1_x.size_per_stage() * kNumL1XStages / kDataBlockBytes, 0);

        // Publish initial free slots after MTE2 finishes clearing L1
        set_intra_blocks<PIPE_MTE2, kNumL1NewResidualStages, kIntraL1NewResidualFlagOffset>(0);
        set_intra_blocks<PIPE_MTE2, kNumL1NewResidualStages, kIntraL1NewResidualFlagOffset>(1);
        set_intra_blocks<PIPE_MTE2, kNumL1XStages, kIntraL1XFlagOffset>(0);
        set_intra_blocks<PIPE_MTE2, kNumL1XStages, kIntraL1XFlagOffset>(1);
        asc_set_atomic_none();

        // MTE1 releases each FN stage before MTE2 overwrites it
        const auto load_fn_gm2l1 = [&](uint32_t h_idx, uint32_t stage_idx) __aicore__ {
            constexpr uint32_t kL1BRouteStride = BLOCK_N * BLOCK_H;
            asc_lock(PIPE_MTE2, kL1FNBufOffset + stage_idx);
            set_mte2_nz(kNumRoutes, 1, BLOCK_N, kL1BRouteStride * sizeof(float) / kDataBlockBytes);
            asc_copy_gm2l1_nd2nz(l1_fn[stage_idx].ptr(), gm_fn.index(0, h_idx).ptr(), gm_fn.stride_outer * sizeof(float),
                                 asc_load_l2_cache_mode::NORMAL_LAST_VICTIM, kNumHCOutputs, BLOCK_H, SHAPE_H * sizeof(float), false);
            asc_unlock(PIPE_MTE2, kL1FNBufOffset + stage_idx);
        };

        // Load this chunk's FN, then advance the producer to the next H or chunk
        const auto prefetch_fn_gm2l1 = [&](uint32_t& m_block_idx, uint32_t& h_idx) __aicore__ {
            if (m_block_idx >= num_m_blocks)
                return;
            load_fn_gm2l1(h_idx, l1_fn_prefetch_stage_idx);
            h_idx += BLOCK_H;
            if (h_idx == h_end_idx) {
                h_idx = h_begin_idx;
                m_block_idx += m_blocks_per_chunk;
            }
            l1_fn_prefetch_stage_idx = (l1_fn_prefetch_stage_idx + 1) % kNumL1FNStages;
        };

        // Refill a residual L1 stage only after its Post MTE1 reads complete
        const auto load_residual_gm2l1 = [&](uint32_t m_block_idx, uint32_t h_idx, uint32_t stage_idx) __aicore__ {
            const uint32_t m_idx = m_block_idx * BLOCK_M;
            const uint32_t actual_m = kFullMBlocks ? BLOCK_M : min(shape_m - m_idx, BLOCK_M);
            asc_lock(PIPE_MTE2, kL1ResidualBufOffset + stage_idx);
            if (actual_m < BLOCK_M) {
                fill_l1(l1_residual[stage_idx].template ptr<int16_t>(), int16_t(0),
                        1, l1_residual.size_per_stage() / kDataBlockBytes, 0);
                asc_sync_pipe(PIPE_MTE2);
            }
            load_matrix<bfloat16_t, BLOCK_M * kNumRoutes, BLOCK_H, pto::TLoadL2Hint::NotAllocKeep>(
                l1_residual[stage_idx].addr, gm_residual.index(m_idx, h_idx).ptr(), actual_m * kNumRoutes, SHAPE_H);
            asc_unlock(PIPE_MTE2, kL1ResidualBufOffset + stage_idx);
        };

        // Load the producer position, then advance it across M, H and chunk boundaries
        const auto prefetch_residual_gm2l1 = [&](uint32_t& m_block_idx, uint32_t& h_idx) __aicore__ {
            if (m_block_idx >= num_m_blocks)
                return;
            load_residual_gm2l1(m_block_idx, h_idx, l1_residual_prefetch_stage_idx);
            const uint32_t m_block_base_idx = m_block_idx / m_blocks_per_chunk * m_blocks_per_chunk;
            m_block_idx += aic_cores_per_split;
            if (m_block_idx >= min(num_m_blocks, m_block_base_idx + m_blocks_per_chunk)) {
                m_block_idx = m_block_base_idx + core_idx_in_k_split;
                h_idx += BLOCK_H;
                if (h_idx == h_end_idx) {
                    h_idx = h_begin_idx;
                    m_block_idx += m_blocks_per_chunk;
                }
            }
            l1_residual_prefetch_stage_idx = (l1_residual_prefetch_stage_idx + 1) % kNumL1ResidualStages;
        };

        const auto run_post_comb_mix_gemm = [&](uint32_t m_block_base_idx, uint32_t m_block_idx) __aicore__ {
            const uint32_t m_idx = m_block_idx * BLOCK_M;
            const uint32_t actual_m = kFullMBlocks ? BLOCK_M : min(shape_m - m_idx, BLOCK_M);
            const bool is_aiv_1_alive = actual_m > SUB_BLOCK_M;
            const uint32_t m_block_idx_in_core = (m_block_idx - m_block_base_idx - core_idx_in_k_split) / aic_cores_per_split;

            wait_intra_block(PIPE_MTE1, 0, kIntraL1XFlagOffset + l1_x_stage_idx);
            is_aiv_1_alive ? wait_intra_block(PIPE_MTE1, 1, kIntraL1XFlagOffset + l1_x_stage_idx) : void();
            wait_intra_block(PIPE_FIX, 0, kIntraUBNewResidualFlagOffset + ub_new_residual_stage_idx);
            is_aiv_1_alive ? wait_intra_block(PIPE_FIX, 1, kIntraUBNewResidualFlagOffset + ub_new_residual_stage_idx) : void();

            asc_lock(PIPE_MTE1, kL1ResidualBufOffset + l1_residual_stage_idx);

            const l1_ptr<bfloat16_t, Major::MN> l1_x_sub_blocks(BLOCK_H, kPostMadXK, l1_x[l1_x_stage_idx].addr);
            const l1_ptr<bfloat16_t, Major::K> l1_coeff_mads(kPostMadM, kNumFP32toBF16Splits * kPostMadK, l1_coeff[m_block_idx_in_core].addr);

            // Finish one AIV's Post stores before switching destinations
            constexpr uint32_t kNumPostMadsPerAIV = kNumPostMadsPerBlock / kNumSubAIVs;
            for (uint32_t post_mad_idx = 0; post_mad_idx < kNumPostMadsPerBlock; ++ post_mad_idx) {
                const uint32_t sub_idx = post_mad_idx / kNumPostMadsPerAIV;
                const uint32_t sub_post_mad_idx = post_mad_idx % kNumPostMadsPerAIV;
                const uint32_t sub_m_idx = m_idx + sub_idx * SUB_BLOCK_M + sub_post_mad_idx * kNumTokensPerPostMad;
                if (kFullMBlocks or sub_m_idx < shape_m) {
                    const auto l0c_new_residual_stage = l0c_new_residual[post_l0c_stage_idx];
                    const auto l0b_residual_x_stage = l0b_residual_x[post_l0b_stage_idx];
                    const auto l0a_coeff_stage = l0a_coeff[post_l0a_stage_idx];

                    const l0b_ptr<bfloat16_t> l0b_residual(kPostMadN, kPostMadResidualK, l0b_residual_x_stage.addr);
                    const l0b_ptr<bfloat16_t> l0b_x(kPostMadN, kPostMadXK, l0b_residual_x_stage.addr + kPostMadN * kPostMadResidualK * sizeof(bfloat16_t));
                    const l0a_ptr<bfloat16_t> l0a_coeff_bf16_split0(kPostMadM, kPostMadK, l0a_coeff_stage.addr);
                    const l0a_ptr<bfloat16_t> l0a_coeff_bf16_split1(kPostMadM, kPostMadK, l0a_coeff_bf16_split0.addr + kPostMadM * kPostMadK * sizeof(bfloat16_t));
                    const l0a_ptr<bfloat16_t> l0a_coeff_bf16_split2(kPostMadM, kPostMadK, l0a_coeff_bf16_split1.addr + kPostMadM * kPostMadK * sizeof(bfloat16_t));

                    asc_lock(PIPE_MTE1, kL0APostCoeffBufOffset + post_l0a_stage_idx);
                    constexpr uint32_t coeff_columns = kNumFP32toBF16Splits * kPostMadK;
                    extract_operand<true, Major::K, bfloat16_t, kPostMadM, coeff_columns, kPostMadM, coeff_columns>(
                        l0a_coeff_stage.addr, l1_coeff_mads[sub_post_mad_idx * kNumSubAIVs + sub_idx].addr,
                        kPostMadM, 0, 0);
                    const uint32_t residual_row = sub_idx * SUB_BLOCK_M * kNumRoutes + sub_post_mad_idx * kPostMadResidualK;
                    extract_operand<false, Major::MN, bfloat16_t, BLOCK_H, BLOCK_M * kNumRoutes, kPostMadN, kPostMadResidualK>(
                        l0b_residual.addr, l1_residual[l1_residual_stage_idx].addr, kPostMadN, 0, residual_row);
                    // TODO: Reuse X across Post groups when the L0B stage maps to the same AIV, including tails
                    extract_operand<false, Major::MN, bfloat16_t, BLOCK_H, kPostMadXK, kPostMadN, kPostMadXK>(
                        l0b_x.addr, l1_x_sub_blocks[sub_idx].addr, kPostMadN, 0, 0);
                    asc_unlock(PIPE_MTE1, kL0BPostBufOffset + post_l0b_stage_idx);
                    asc_lock(PIPE_M, kL0BPostBufOffset + post_l0b_stage_idx);
                    multiply<bfloat16_t, kPostMadM, kPostMadN, kPostMadK, pto::AccPhase::Partial>(
                        l0c_new_residual_stage.addr, l0a_coeff_bf16_split0.addr, l0b_residual_x_stage.addr, kPostMadM, true);
                    multiply<bfloat16_t, kPostMadM, kPostMadN, kPostMadK, pto::AccPhase::Partial>(
                        l0c_new_residual_stage.addr, l0a_coeff_bf16_split1.addr, l0b_residual_x_stage.addr, kPostMadM, false);
                    multiply<bfloat16_t, kPostMadM, kPostMadN, kPostMadK, pto::AccPhase::Final>(
                        l0c_new_residual_stage.addr, l0a_coeff_bf16_split2.addr, l0b_residual_x_stage.addr, kPostMadM, false);
                    asc_unlock(PIPE_M, kL0BPostBufOffset + post_l0b_stage_idx);
                    const ub_ptr<bfloat16_t> ub_new_residual_post_mad(kPostMadM, kPostMadN, ub_new_residual[ub_new_residual_stage_idx].addr + sub_post_mad_idx * kPostMadM * kPostMadN * sizeof(bfloat16_t));
                    send_post_result<kPostMadM, kPostMadN>(
                        ub_new_residual_post_mad.addr, l0c_new_residual_stage.addr, sub_idx);
                    post_l0a_stage_idx = (post_l0a_stage_idx + 1) % kNumPostL0AStages;
                    post_l0b_stage_idx = (post_l0b_stage_idx + 1) % kNumPostL0BStages;
                    post_l0c_stage_idx = (post_l0c_stage_idx + 1) % kNumPostL0CStages;
                }
                // Each live AIV consumes both flags, including for its padded tail
                if ((sub_post_mad_idx + 1) % kNumPostFixesPerVF == 0 and (sub_idx == 0 or is_aiv_1_alive)) {
                    const uint32_t flag_idx = kIntraUBNewResidualFlagOffset +
                        sub_post_mad_idx / kNumPostFixesPerVF * kNumUBNewResidualStages + ub_new_residual_stage_idx;
                    set_intra_block(PIPE_FIX, sub_idx, flag_idx);
                }
            }
            asc_unlock(PIPE_MTE1, kL1ResidualBufOffset + l1_residual_stage_idx);
            l1_residual_stage_idx = (l1_residual_stage_idx + 1) % kNumL1ResidualStages;

            set_intra_block(PIPE_MTE1, 0, kIntraL1XFlagOffset + l1_x_stage_idx);
            is_aiv_1_alive ? set_intra_block(PIPE_MTE1, 1, kIntraL1XFlagOffset + l1_x_stage_idx) : void();

            l1_x_stage_idx = (l1_x_stage_idx + 1) % kNumL1XStages;
            ub_new_residual_stage_idx = (ub_new_residual_stage_idx + 1) % kNumUBNewResidualStages;
        };

        // Consume AIV FP32 NZ input and retain this M32 accumulator across H blocks
        const auto run_prenorm_gemm = [&](uint32_t m_block_base_idx, uint32_t m_block_idx,
                                          uint32_t h_idx, bool restore_fn, bool release_post_l0b, bool advance_post_across_h) __aicore__ {
            // L0B (8 KiB/slice, total 64KiB): FN MAD order 0 -> 7
            // FN:    [ 0  1  2  3 | 4  5  6  7 ]
            // Usage: [resident FN | Post  0..3 ]
            // Restore FN 4..7 from L1 after Post; the final M block reuses them
            constexpr uint32_t kFNRestoreK = kNumPostL0BStages * kNumFNMadSlicesPerPostL0BStage * kPrenormMadK;
            constexpr uint32_t kFNRestoreKBegin = BLOCK_K - kFNRestoreK;

            const uint32_t m_block_end_idx = min(num_m_blocks, m_block_base_idx + m_blocks_per_chunk);
            const uint32_t m_idx = m_block_idx * BLOCK_M;
            const uint32_t prenorm_l0c_stage_idx = (m_block_idx - m_block_base_idx) / aic_cores_per_split;
            const uint32_t actual_m = kFullMBlocks ? kPrenormMadM : min(shape_m - m_idx, kPrenormMadM);
            const bool is_aiv_1_alive = actual_m > SUB_BLOCK_M;
            const auto l0c_prenorm_stage = l0c_prenorm[prenorm_l0c_stage_idx].as_mad_aligned(actual_m, kPrenormMadN);

            if (m_block_idx == m_block_base_idx + core_idx_in_k_split) {
                asc_lock(PIPE_MTE1, kL1FNBufOffset + l1_fn_stage_idx);
                extract_operand<false, Major::K, float, BLOCK_N, BLOCK_K, BLOCK_N, kFNRestoreKBegin>(
                    l0b_fn.addr, l1_fn[l1_fn_stage_idx].addr, BLOCK_N, 0, 0);
            }
#ifdef MHC_REPLAY
            // A skipped tile never transfers Post back to L1. Reload the upper
            // FN slices on every selected tile, including the last in the wave.
            restore_fn = true;
            release_post_l0b = true;
            advance_post_across_h = true;
            if (!args.replay->needs(m_idx, BLOCK_M)) {
                if (m_block_idx + aic_cores_per_split >= m_block_end_idx) {
                    asc_unlock(PIPE_MTE1, kL1FNBufOffset + l1_fn_stage_idx);
                    l1_fn_stage_idx = (l1_fn_stage_idx + 1) % kNumL1FNStages;
                    prefetch_fn_gm2l1(prefetch_fn_m_block_idx, prefetch_fn_h_idx);
                }
                return;
            }
#endif
            wait_intra_block(PIPE_MTE1, 0, kIntraL1NewResidualFlagOffset + l1_new_residual_stage_idx);
            is_aiv_1_alive ? wait_intra_block(PIPE_MTE1, 1, kIntraL1NewResidualFlagOffset + l1_new_residual_stage_idx) : void();
            for (uint32_t k_idx = 0; k_idx < BLOCK_K; k_idx += kPrenormMadK) {
                // Post aliases the last four FN slices; consume the first four before restoring them
                if (restore_fn and k_idx == kFNRestoreKBegin) {
                    for (uint32_t stage_idx = 0; stage_idx < kNumPostL0BStages; ++ stage_idx)
                        asc_lock(PIPE_MTE1, kL0BPostBufOffset + stage_idx);
                    extract_operand<false, Major::K, float, BLOCK_N, BLOCK_K, BLOCK_N, kFNRestoreK>(
                        l0b_fn[kFNRestoreKBegin / kPrenormMadK].addr, l1_fn[l1_fn_stage_idx].addr,
                        BLOCK_N, 0, kFNRestoreKBegin);
                    for (uint32_t stage_idx = 0; stage_idx < kNumPostL0BStages; ++ stage_idx)
                        asc_unlock(PIPE_MTE1, kL0BPostBufOffset + stage_idx);
                    // Keep FN in L1 until the last M block that restores its upper slices
                    if (m_block_idx + (advance_post_across_h ? 1 : 2) * aic_cores_per_split >= m_block_end_idx) {
                        asc_unlock(PIPE_MTE1, kL1FNBufOffset + l1_fn_stage_idx);
                        l1_fn_stage_idx = (l1_fn_stage_idx + 1) % kNumL1FNStages;
                        prefetch_fn_gm2l1(prefetch_fn_m_block_idx, prefetch_fn_h_idx);
                    }
                }
                if (restore_fn and k_idx >= kFNRestoreKBegin and (k_idx - kFNRestoreKBegin) % (kNumFNMadSlicesPerPostL0BStage * kPrenormMadK) == 0)
                    asc_lock(PIPE_M, kL0BPostBufOffset + (k_idx - kFNRestoreKBegin) / (kNumFNMadSlicesPerPostL0BStage * kPrenormMadK));
                const auto l0a_new_residual_stage = l0a_new_residual[prenorm_l0a_stage_idx].as_mad_aligned(actual_m, kPrenormMadK);
                asc_lock(PIPE_MTE1, kL0APrenormBufOffset + prenorm_l0a_stage_idx);

                extract_operand<true, Major::K, float, BLOCK_M, BLOCK_K, BLOCK_M, kPrenormMadK>(
                    l0a_new_residual_stage.addr, l1_new_residual[l1_new_residual_stage_idx].addr,
                    aligned(actual_m, FRAC_MN), 0, k_idx);
                asc_unlock(PIPE_MTE1, kL0APrenormBufOffset + prenorm_l0a_stage_idx);
                asc_lock(PIPE_M, kL0APrenormBufOffset + prenorm_l0a_stage_idx);
                const auto fn_addr = l0b_fn[k_idx / kPrenormMadK].addr;
                if (h_idx + BLOCK_H == h_end_idx and k_idx + kPrenormMadK == BLOCK_K)
                    multiply<float, kPrenormMadM, kPrenormMadN, kPrenormMadK, pto::AccPhase::Final>(
                        l0c_prenorm_stage.addr, l0a_new_residual_stage.addr, fn_addr, actual_m, false);
                else
                    multiply<float, kPrenormMadM, kPrenormMadN, kPrenormMadK, pto::AccPhase::Partial>(
                        l0c_prenorm_stage.addr, l0a_new_residual_stage.addr, fn_addr, actual_m,
                        h_idx == h_begin_idx and k_idx == 0);
                asc_unlock(PIPE_M, kL0APrenormBufOffset + prenorm_l0a_stage_idx);
                // Release a Post L0B stage after Prenorm consumes all of its FN slices
                if (release_post_l0b and k_idx >= kFNRestoreKBegin and (k_idx - kFNRestoreKBegin + kPrenormMadK) % (kNumFNMadSlicesPerPostL0BStage * kPrenormMadK) == 0)
                    asc_unlock(PIPE_M, kL0BPostBufOffset + (k_idx - kFNRestoreKBegin) / (kNumFNMadSlicesPerPostL0BStage * kPrenormMadK));
                prenorm_l0a_stage_idx = (prenorm_l0a_stage_idx + 1) % kNumPrenormL0AStages;
            }
            set_intra_block(PIPE_MTE1, 0, kIntraL1NewResidualFlagOffset + l1_new_residual_stage_idx);
            is_aiv_1_alive ? set_intra_block(PIPE_MTE1, 1, kIntraL1NewResidualFlagOffset + l1_new_residual_stage_idx) : void();
            l1_new_residual_stage_idx = (l1_new_residual_stage_idx + 1) % kNumL1NewResidualStages;
        };

        static_assert(kNumL1FNStages <= kNumL1ResidualStages);
        // Seed the first Post inputs before filling the remaining FN slots
        for (uint32_t stage_idx = 0; stage_idx < kNumL1ResidualStages; ++ stage_idx) {
            if (stage_idx < kNumL1FNStages)
                prefetch_fn_gm2l1(prefetch_fn_m_block_idx, prefetch_fn_h_idx);
            prefetch_residual_gm2l1(prefetch_residual_m_block_idx, prefetch_residual_h_idx);
        }

        // Walk resident M chunks; visit every H128 before storing the Prenorm partials
        for (uint32_t m_block_base_idx = 0; m_block_base_idx < num_m_blocks; m_block_base_idx += m_blocks_per_chunk) {
            const uint32_t m_block_end_idx = min(num_m_blocks, m_block_base_idx + m_blocks_per_chunk);
            const uint32_t m_block_begin_idx = m_block_base_idx + core_idx_in_k_split;
            if (m_block_begin_idx < m_block_end_idx) {
                const uint32_t m_block_last_idx = m_block_begin_idx +
                    (ceil_div(m_block_end_idx - m_block_begin_idx, aic_cores_per_split) - 1) * aic_cores_per_split;
                const bool advance_post_across_h = BLOCK_M == 16 or m_block_last_idx == m_block_begin_idx;
                for (uint32_t h_idx = h_begin_idx; h_idx < h_end_idx; h_idx += BLOCK_H) {
                    for (uint32_t m_block_idx = m_block_begin_idx; m_block_idx < m_block_end_idx; m_block_idx += aic_cores_per_split) {
                        run_post_comb_mix_gemm(m_block_base_idx, m_block_idx);
                        prefetch_residual_gm2l1(prefetch_residual_m_block_idx, prefetch_residual_h_idx);
                        // Keep Post ahead of Prenorm, crossing H when the final FN slice is restored.
                        if (m_block_idx != m_block_begin_idx)
                            run_prenorm_gemm(m_block_base_idx, m_block_idx - aic_cores_per_split,
                                             h_idx, /*restore_fn=*/true,
                                             /*release_post_l0b=*/advance_post_across_h or m_block_idx + aic_cores_per_split < m_block_end_idx, advance_post_across_h);
                        else if (advance_post_across_h and h_idx > h_begin_idx)
                            run_prenorm_gemm(m_block_base_idx, m_block_last_idx,
                                             h_idx - BLOCK_H, /*restore_fn=*/true, /*release_post_l0b=*/true, advance_post_across_h);
                    }
                    if (not advance_post_across_h)
                        run_prenorm_gemm(m_block_base_idx, m_block_last_idx, h_idx,
                                         /*restore_fn=*/false, /*release_post_l0b=*/true, advance_post_across_h);
                }
                if (advance_post_across_h)
                    run_prenorm_gemm(m_block_base_idx, m_block_last_idx, h_end_idx - BLOCK_H,
                                     /*restore_fn=*/true, /*release_post_l0b=*/true, advance_post_across_h);
                // Each split publishes its own partial; consumers reduce in split order
                for (uint32_t m_block_idx = m_block_begin_idx; m_block_idx < m_block_end_idx; m_block_idx += aic_cores_per_split) {
                    const uint32_t m_idx = m_block_idx * BLOCK_M;
#ifdef MHC_REPLAY
                    if (!args.replay->needs(m_idx, BLOCK_M))
                        continue;
#endif
                    const uint32_t prenorm_l0c_stage_idx = (m_block_idx - m_block_base_idx) / aic_cores_per_split;
                    const uint32_t actual_m = kFullMBlocks ? BLOCK_M : min(shape_m - m_idx, BLOCK_M);
                    const auto l0c_prenorm_stage = l0c_prenorm[prenorm_l0c_stage_idx].as_mad_aligned(actual_m, kNumHCOutputs);
                    const uint64_t workspace_m_idx = get_workspace_m_idx<kNumKSplits, BLOCK_M>(m_idx, k_split_idx);
                    write_prenorm<BLOCK_M, kNumHCOutputs>(
                        gm_prenorm.index(workspace_m_idx, 0).ptr(), l0c_prenorm_stage.addr, actual_m);
                }
            }
            // Two notification slots: reclaim only when this slot is reused
            const uint32_t flag = kIntraPrenormFlagOffset + m_block_base_idx / m_blocks_per_chunk % kNumChunkStages;
            if (m_block_base_idx >= kNumChunkStages * m_blocks_per_chunk) {
                wait_intra_block(PIPE_FIX, 0, flag);
                wait_intra_block(PIPE_FIX, 1, flag);
            }
            set_intra_block(PIPE_FIX, 0, flag);
            set_intra_block(PIPE_FIX, 1, flag);
        }
        const uint32_t num_chunks = ceil_div(num_m_blocks, m_blocks_per_chunk);
        for (uint32_t stage_idx = 0; stage_idx < min(num_chunks, kNumChunkStages); ++ stage_idx) {
            const uint32_t flag = kIntraPrenormFlagOffset + stage_idx;
            wait_intra_block(PIPE_FIX, 0, flag);
            wait_intra_block(PIPE_FIX, 1, flag);
        }
    }

    // AIV: feed Post/Prenorm, compute PreApply/statistics and overlap older-chunk Norm/Quant
    if DG_IS_AIV {
        // Post buffers and stages
        constexpr uint32_t kNumUBXStages = 4;
        constexpr uint32_t kNumUBPostCoeffStages = 2;
        constexpr uint32_t kNumUBXNZStages = kNumUBPostCoeffStages;
        constexpr ub_ptr<bfloat16_t> ub_x{SUB_BLOCK_M, BLOCK_H, ub_new_residual.offset(kNumUBNewResidualStages)};
        constexpr ub_ptr<float> ub_post_mix{SUB_BLOCK_M, kNumRoutes, ub_x.offset(kNumUBXStages)};
        constexpr ub_ptr<float> ub_comb_res_mix{SUB_BLOCK_M, kNumRoutes * kNumRoutes, ub_post_mix.offset(kNumUBXStages)};
        constexpr ub_ptr<float> ub_shifted_prev_mix{SUB_BLOCK_M, kNumRoutes, ub_comb_res_mix.offset(kNumUBXStages)};
        constexpr ub_ptr<bfloat16_t> ub_post_coeff_matrix{kNumPostMadsPerBlock / kNumSubAIVs * kPostMadM, kNumFP32toBF16Splits * kPostMadK, ub_shifted_prev_mix.offset(kNumUBXStages)};
        constexpr ub_ptr<bfloat16_t> ub_x_nz{BLOCK_H / kPostFracK, (SUB_BLOCK_M + 1) * kPostFracK, ub_post_coeff_matrix.offset(kNumUBPostCoeffStages)};

        // PreApply buffers and stages
        constexpr uint32_t kNumUBYBF16Stages = 2;
        constexpr ub_ptr<bfloat16_t> ub_y_bf16{SUB_BLOCK_M, BLOCK_H, ub_x_nz.offset(kNumUBXNZStages)};

        // Prenorm buffers
        constexpr uint32_t FRAC_K = get_frac_k<float>();
        constexpr uint32_t VL_b32 = sizeof(vector_float) / sizeof(float);
        constexpr uint32_t kNumUBNewResidualNZStages = 2;
        constexpr ub_ptr<float> ub_new_residual_nz{BLOCK_K / FRAC_K, (SUB_BLOCK_M + 1) * FRAC_K, ub_y_bf16.offset(kNumUBYBF16Stages)};

        // Chunk square sums for Mix and Norm; one ID protects all resident M blocks
        constexpr uint32_t kNumUBSqrSumStages = 1;
        constexpr ub_ptr<float> ub_hc_sqr_sum{1, VL_b32, ub_new_residual_nz.offset(kNumUBNewResidualNZStages)};
        constexpr ub_ptr<float> ub_rms_sqr_sum{1, VL_b32, ub_hc_sqr_sum.offset(kNumPrenormL0CStages)};

        // Local buffer IDs
        constexpr uint32_t kUBXBufOffset = 0;
        constexpr uint32_t kUBPostCoeffBufOffset = kUBXBufOffset + kNumUBXStages;
        constexpr uint32_t kUBXNZBufOffset = kUBPostCoeffBufOffset + kNumUBPostCoeffStages;
        constexpr uint32_t kUBNewResidualBufOffset = kUBXNZBufOffset + kNumUBXNZStages;
        constexpr uint32_t kUBNewResidualNZBufOffset = kUBNewResidualBufOffset + kNumUBNewResidualStages;
        constexpr uint32_t kUBYBF16BufOffset = kUBNewResidualNZBufOffset + kNumUBNewResidualNZStages;
        constexpr uint32_t kUBSqrSumBufOffset = kUBYBF16BufOffset + kNumUBYBF16Stages;

        constexpr uint32_t kUBEndOffset = ub_rms_sqr_sum.offset(kNumPrenormL0CStages);
        constexpr uint32_t kBufEndOffset = kUBSqrSumBufOffset + kNumUBSqrSumStages;

        // Storage and synchronization constraints
        // Keep the derived coefficient stages rotating evenly across L1 X wraparound
        static_assert(kNumL1XStages % kNumUBPostCoeffStages == 0);
        static_assert(kUBEndOffset <= UBSizeBytes and kBufEndOffset <= 32);

        constexpr uint32_t kNumMainStepsBeforeNorm = 4;
        const uint32_t sqr_sum_m_stride = aic_cores_per_split * BLOCK_M;
        const uint32_t sqr_sum_gm_stride = kNumKSplits * sqr_sum_m_stride * sizeof(float);

        // RMS groups contain whole producer stores and whole epilogue tasks
        constexpr uint32_t kRMSSqrSumBlockM = kEpilogueBlockM > SUB_BLOCK_M ? kEpilogueBlockM : SUB_BLOCK_M;
        static_assert(kRMSSqrSumBlockM % SUB_BLOCK_M == 0 and kRMSSqrSumBlockM % kEpilogueBlockM == 0 and BLOCK_M % kRMSSqrSumBlockM == 0);
        static_assert(not kSplitNormQuant or (kStoreBF16 and kStoreFP8));
        // Place epilogue storage and buffer IDs after the main AIV workspace
        constexpr uint32_t kNormQuantBudgetPerMainStep = SUB_BLOCK_M * BLOCK_H;
        using NormQuant = NormQuantEpilogue<
            SHAPE_H, kEpilogueBlockM, NORM_BLOCK_H, BLOCK_H, kNumKSplits, kUBEndOffset,
            kBufEndOffset, kIsSFRowMajor, kStoreBF16, kStoreFP8, kRMSSqrSumBlockM, kSplitNormQuant,
            kFixedWorkers * kNumSubAIVs>;
        using Mix = MixEpilogue<
            SHAPE_H, kNumHCOutputs, kEpilogueBlockM, kNumRoutes, kNumKSplits,
            aligned(NormQuant::get_ub_end_offset(), sizeof(vector_float)),
            kFixedWorkers * kNumSubAIVs>;
        static_assert(kNumTokensPerAIC % (kNumKSplits * kNumSubAIVs * kEpilogueBlockM) == 0);
        const uint32_t epilogue_blocks_per_chunk = tokens_per_chunk / kEpilogueBlockM;

        // AIV identity and sub-block position
        const uint32_t sub_idx = lane;
        const uint32_t aiv_idx = worker * kNumSubAIVs + sub_idx;
        const uint32_t sub_m_offset = sub_idx * SUB_BLOCK_M;

        // AIV consumer stages: X, BF16/NZ new residual and the L1 handoffs
        uint32_t ub_x_stage_idx = 0;
        uint32_t ub_new_residual_stage_idx = 0;
        uint32_t ub_new_residual_nz_stage_idx = 0;
        uint32_t ub_y_bf16_stage_idx = 0;
        uint32_t l1_x_stage_idx = 0;
        uint32_t l1_new_residual_stage_idx = 0;

        // AIV prefetch stage and M/H position
        uint32_t ub_x_prefetch_stage_idx = 0;
        uint32_t prefetch_x_m_block_idx = core_idx_in_k_split;
        uint32_t prefetch_x_h_idx = h_begin_idx;

        // Epilogue completion notifications and private Mix/NQ state
        uint32_t chunk_stage_idx = 0;
        using Epilogue = MegaHCEpilogue<
            NormQuant, Mix, NORM_BLOCK_H,
            kFFTSChunkFlagOffset, kNumChunkStages, kNormQuantBudgetPerMainStep>;
        const uint32_t mix_aiv_idx = kMixOnTailAIVs ? aiv_cores - 1 - aiv_idx : aiv_idx;
        Epilogue epilogue{NormQuant{norm_args, shape_m, aiv_idx, aiv_cores, gm_rms_sqr_sum},
                          Mix{mix_args, shape_m, mix_aiv_idx, aiv_cores, gm_prenorm, gm_sqr_sum},
                          epilogue_blocks_per_chunk};
#ifdef MHC_REPLAY
        epilogue.norm_quant.replay = args.replay;
        epilogue.mix.replay = args.replay;
#endif

        set_intra_blocks<PIPE_MTE3, kNumUBNewResidualStages, kIntraUBNewResidualFlagOffset>(sub_idx);
        asc_set_atomic_none();
        for (uint32_t stage_idx = 0; stage_idx < kNumUBPostCoeffStages; ++ stage_idx)
            vf_init_post_coeff<ub_post_coeff_matrix.size_per_stage() / sizeof(bfloat16_t)>(ub_post_coeff_matrix[stage_idx].ptr());
        // Join initialization before idle AIVs reuse main UB for final Norm/Quant
        asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(kNumPipeEvents - 1));
        asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(kNumPipeEvents - 1));

        const auto load_x_coeff_gm2ub = [&](uint32_t m_block_idx, uint32_t h_idx, uint32_t stage_idx) __aicore__ {
            const uint32_t m_idx = m_block_idx * BLOCK_M;
            const uint32_t actual_m = kFullMBlocks ? BLOCK_M : min(shape_m - m_idx, BLOCK_M);
            const uint32_t sub_m_idx = m_idx + sub_m_offset;
            const uint32_t sub_actual_m = actual_m > sub_m_offset ? min(actual_m - sub_m_offset, SUB_BLOCK_M) : 0;
            if (sub_actual_m == 0)
                return;
            asc_lock(PIPE_MTE2, kUBXBufOffset + stage_idx);
            copy_gm_to_ub(ub_x[stage_idx].ptr(), gm_layer_input.index(sub_m_idx, h_idx).ptr(), sub_actual_m,
                          BLOCK_H, SHAPE_H * sizeof(bfloat16_t), asc_load_l2_cache_mode::NOTALLOC_KEEP);
            if (h_idx == h_begin_idx) {
                copy_gm_to_ub(ub_post_mix[stage_idx].ptr(), gm_post_mix.index(sub_m_idx, 0).ptr(), 1,
                              sub_actual_m * kNumRoutes, sub_actual_m * kNumRoutes * sizeof(float),
                              asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
                copy_gm_to_ub(ub_comb_res_mix[stage_idx].ptr(), gm_comb_res_mix.batch(sub_m_idx).ptr(), 1,
                              sub_actual_m * kNumRoutes * kNumRoutes,
                              sub_actual_m * kNumRoutes * kNumRoutes * sizeof(float), asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
            }
            copy_gm_to_ub(ub_shifted_prev_mix[stage_idx].ptr(), gm_shifted_prev_mix.index(sub_m_idx, 0).ptr(), 1,
                          sub_actual_m * kNumRoutes, sub_actual_m * kNumRoutes * sizeof(float),
                          asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);

            asc_unlock(PIPE_MTE2, kUBXBufOffset + stage_idx);
        };

        const auto prefetch_x_coeff_gm2ub = [&](uint32_t& m_block_idx, uint32_t& h_idx) __aicore__ {
            if (m_block_idx >= num_m_blocks)
                return;
            load_x_coeff_gm2ub(m_block_idx, h_idx, ub_x_prefetch_stage_idx);
            const uint32_t m_block_base_idx = m_block_idx / m_blocks_per_chunk * m_blocks_per_chunk;
            m_block_idx += aic_cores_per_split;
            if (m_block_idx >= min(num_m_blocks, m_block_base_idx + m_blocks_per_chunk)) {
                m_block_idx = m_block_base_idx + core_idx_in_k_split;
                h_idx += BLOCK_H;
                if (h_idx == h_end_idx) {
                    h_idx = h_begin_idx;
                    m_block_idx += m_blocks_per_chunk;
                }
            }
            ub_x_prefetch_stage_idx = (ub_x_prefetch_stage_idx + 1) % kNumUBXStages;
        };

        const auto prepare_x_coeff_ub2l1 = [&](uint32_t m_block_base_idx, uint32_t m_block_idx, uint32_t h_idx, uint32_t ub_x_prepare_stage_idx) __aicore__ {
            if (m_block_idx >= min(num_m_blocks, m_block_base_idx + m_blocks_per_chunk))
                return;

            const auto ub_x_stage = ub_x[ub_x_prepare_stage_idx];
            const uint32_t sub_m_idx = m_block_idx * BLOCK_M + sub_m_offset;
            const uint32_t sub_actual_m = kFullMBlocks ? SUB_BLOCK_M : (sub_m_idx < shape_m ? min(shape_m - sub_m_idx, SUB_BLOCK_M) : 0);
            if (sub_actual_m == 0) {
                l1_x_stage_idx = (l1_x_stage_idx + 1) % kNumL1XStages;
                return;
            }

            // Keep X/coeff locked until PreApply consumes shifted_prev_mix
            asc_lock(PIPE_V, kUBXBufOffset + ub_x_prepare_stage_idx);
            const uint32_t ub_x_coeff_stage_idx = l1_x_stage_idx % kNumUBPostCoeffStages;
            wait_intra_block(PIPE_MTE3, sub_idx, kIntraL1XFlagOffset + l1_x_stage_idx);

            // Pack coefficients once for this M block
            if (h_idx == h_begin_idx) {
                asc_lock(PIPE_V, kUBPostCoeffBufOffset + ub_x_coeff_stage_idx);
                vf_prepare_post_coeff<SUB_BLOCK_M, kNumRoutes, kPostMadM, kPostMadK, kPostMadResidualK, kNumFP32toBF16Splits>(
                    ub_comb_res_mix[ub_x_prepare_stage_idx].ptr(), ub_post_mix[ub_x_prepare_stage_idx].ptr(),
                    ub_post_coeff_matrix[ub_x_coeff_stage_idx].ptr());
                asc_unlock(PIPE_V, kUBPostCoeffBufOffset + ub_x_coeff_stage_idx);

                // Copy the coefficient matrices to L1
                const uint32_t m_block_idx_in_core = (m_block_idx - m_block_base_idx - core_idx_in_k_split) / aic_cores_per_split;
                const l1_ptr<bfloat16_t, Major::K> l1_coeff_mads(kPostMadM, kNumFP32toBF16Splits * kPostMadK, l1_coeff[m_block_idx_in_core].addr);
                asc_lock(PIPE_MTE3, kUBPostCoeffBufOffset + ub_x_coeff_stage_idx);
                asc_copy_ub2l1(l1_coeff_mads[sub_idx].ptr(),
                               ub_post_coeff_matrix[ub_x_coeff_stage_idx].ptr(), kNumPostMadsPerBlock / kNumSubAIVs,
                               kPostMadM * kNumFP32toBF16Splits * kPostMadK * sizeof(bfloat16_t) / kDataBlockBytes, 0,
                               (kNumSubAIVs - 1) * kPostMadM * kNumFP32toBF16Splits * kPostMadK * sizeof(bfloat16_t) / kDataBlockBytes);
                asc_unlock(PIPE_MTE3, kUBPostCoeffBufOffset + ub_x_coeff_stage_idx);
            }

            // Each AIV uses its own X fractal; rows beyond SUB_BLOCK_M stay zero
            asc_lock(PIPE_V, kUBXNZBufOffset + ub_x_coeff_stage_idx);
            vf_pack_x_nz<SUB_BLOCK_M, BLOCK_H>(
                ub_x_stage.ptr(), ub_x_nz[ub_x_coeff_stage_idx].ptr(), sub_actual_m);
            asc_unlock(PIPE_V, kUBXNZBufOffset + ub_x_coeff_stage_idx);

            // Copy X to L1 and notify Post
            asc_lock(PIPE_MTE3, kUBXNZBufOffset + ub_x_coeff_stage_idx);
            const l1_ptr<bfloat16_t, Major::MN> l1_x_sub_blocks(BLOCK_H, kPostMadXK, l1_x[l1_x_stage_idx].addr);
            asc_copy_ub2l1(l1_x_sub_blocks[sub_idx].ptr(), ub_x_nz[ub_x_coeff_stage_idx].ptr(),
                           BLOCK_H / kPostFracK, SUB_BLOCK_M, 1,
                           kPostMadXK - SUB_BLOCK_M);
            set_intra_block(PIPE_MTE3, sub_idx, kIntraL1XFlagOffset + l1_x_stage_idx);
            asc_unlock(PIPE_MTE3, kUBXNZBufOffset + ub_x_coeff_stage_idx);

            l1_x_stage_idx = (l1_x_stage_idx + 1) % kNumL1XStages;
        };

        const auto prefetch_prepare_x_coeff = [&](uint32_t m_block_base_idx, uint32_t m_block_idx, uint32_t h_idx) __aicore__ {
            // Seed the first input; later H blocks are prepared by their predecessor
            if (m_block_base_idx == 0 and m_block_idx == core_idx_in_k_split and h_idx == h_begin_idx)
                prepare_x_coeff_ub2l1(m_block_base_idx, m_block_idx, h_idx, ub_x_stage_idx);

            // Prepare one input ahead across M, H and chunk boundaries
            const bool is_last_m = m_block_idx + aic_cores_per_split >= min(num_m_blocks, m_block_base_idx + m_blocks_per_chunk);
            const bool is_next_chunk = is_last_m and h_idx + BLOCK_H == h_end_idx;
            const uint32_t next_m_block_base_idx = is_next_chunk ? m_block_base_idx + m_blocks_per_chunk : m_block_base_idx;
            prepare_x_coeff_ub2l1(next_m_block_base_idx,
                                  is_last_m ? next_m_block_base_idx + core_idx_in_k_split : m_block_idx + aic_cores_per_split,
                                  is_last_m ? (is_next_chunk ? h_begin_idx : h_idx + BLOCK_H) : h_idx,
                                  (ub_x_stage_idx + 1) % kNumUBXStages);
        };

        const auto process_new_residual_ub2gm_ub2l1 = [&](uint32_t m_block_base_idx, uint32_t m_block_idx, uint32_t h_idx) __aicore__ {
            const uint32_t m_block_idx_in_core = (m_block_idx - m_block_base_idx - core_idx_in_k_split) / aic_cores_per_split;
            const uint32_t m_idx = m_block_idx * BLOCK_M;
            const uint32_t actual_m = kFullMBlocks ? BLOCK_M : min(shape_m - m_idx, BLOCK_M);
            const uint32_t sub_m_idx = m_idx + sub_m_offset;
            const uint32_t sub_actual_m = actual_m > sub_m_offset ? min(actual_m - sub_m_offset, SUB_BLOCK_M) : 0;

            if (sub_actual_m > 0) {
                const auto ub_new_residual_stage = ub_new_residual[ub_new_residual_stage_idx];
                const auto ub_new_residual_nz_stage = ub_new_residual_nz[ub_new_residual_nz_stage_idx];
                const auto ub_y_bf16_stage = ub_y_bf16[ub_y_bf16_stage_idx];
                const auto ub_shifted_prev_mix_stage = ub_shifted_prev_mix[ub_x_stage_idx];

                // Receive Post outputs and cast them to FP32 NZ
                asc_lock(PIPE_V, kUBNewResidualBufOffset + ub_new_residual_stage_idx);

                #pragma unroll
                for (uint32_t new_residual_block_idx = 0; new_residual_block_idx < kNumPostVFBlocks; ++ new_residual_block_idx) {
                    const uint32_t flag_idx = kIntraUBNewResidualFlagOffset +
                        new_residual_block_idx * kNumUBNewResidualStages + ub_new_residual_stage_idx;
                    wait_intra_block(PIPE_V, sub_idx, flag_idx);
                    if (new_residual_block_idx == 0)
                        asc_lock(PIPE_V, kUBNewResidualNZBufOffset + ub_new_residual_nz_stage_idx);
                    const uint32_t sub_m_begin = new_residual_block_idx * kPostVFBlockM;
                    if (sub_m_begin < sub_actual_m)
                        vf_cast_new_residual_nz<SUB_BLOCK_M, BLOCK_H, kNumRoutes>(
                            ub_new_residual_stage.ptr() + sub_m_begin * BLOCK_K,
                            ub_new_residual_nz_stage.ptr() + sub_m_begin * FRAC_K,
                            min(aligned(sub_actual_m - sub_m_begin, kNumTokensPerPostMad), kPostVFBlockM));
                }
                asc_unlock(PIPE_V, kUBNewResidualNZBufOffset + ub_new_residual_nz_stage_idx);

                // Copy NZ to L1 and notify Prenorm
                asc_lock(PIPE_MTE3, kUBNewResidualNZBufOffset + ub_new_residual_nz_stage_idx);
#ifdef MHC_REPLAY
                if (args.replay->needs(m_idx, BLOCK_M))
#endif
                {
                    wait_intra_block(PIPE_MTE3, sub_idx, kIntraL1NewResidualFlagOffset + l1_new_residual_stage_idx);
                    asc_copy_ub2l1(l1_new_residual[l1_new_residual_stage_idx].ptr() + sub_m_offset * FRAC_K,
                                   ub_new_residual_nz_stage.ptr(), BLOCK_K / FRAC_K, SUB_BLOCK_M, 1, SUB_BLOCK_M);
                    set_intra_block(PIPE_MTE3, sub_idx, kIntraL1NewResidualFlagOffset + l1_new_residual_stage_idx);
                }
                asc_unlock(PIPE_MTE3, kUBNewResidualNZBufOffset + ub_new_residual_nz_stage_idx);

                // Acquire square sums at the chunk's first V write
                if (h_idx == h_begin_idx and m_block_idx_in_core == 0)
                    asc_lock(PIPE_V, kUBSqrSumBufOffset);

                // PreApply and square sums; V ordering protects NZ reads from the next V overwrite
                asc_lock(PIPE_V, kUBYBF16BufOffset + ub_y_bf16_stage_idx);
                vf_preapply_sqr_sum_from_nz<SUB_BLOCK_M, BLOCK_H, kNumRoutes>(
                    ub_new_residual_nz_stage.ptr(), ub_hc_sqr_sum[m_block_idx_in_core].ptr(),
                    ub_shifted_prev_mix_stage.ptr(), ub_y_bf16_stage.ptr(),
                    ub_rms_sqr_sum[m_block_idx_in_core].ptr(), sub_actual_m, h_idx == h_begin_idx);
                asc_unlock(PIPE_V, kUBYBF16BufOffset + ub_y_bf16_stage_idx);
                // Release the X/coeff stage held by prepare_x_coeff_ub2l1
                asc_unlock(PIPE_V, kUBXBufOffset + ub_x_stage_idx);
                asc_unlock(PIPE_V, kUBNewResidualBufOffset + ub_new_residual_stage_idx);

                // Store new residual and intermediate BF16 Y
                asc_lock(PIPE_MTE3, kUBNewResidualBufOffset + ub_new_residual_stage_idx);
#ifdef MHC_REPLAY
                args.replay->emit(sub_m_idx, sub_actual_m, [&](uint32_t src, uint32_t dst, uint32_t length) __aicore__ {
                    copy_ub_to_gm(norm_args.new_residual.index(dst, h_idx).ptr(), ub_new_residual_stage.ptr() + src * BLOCK_K,
                                  length * kNumRoutes, BLOCK_H, SHAPE_H * sizeof(bfloat16_t),
                                  asc_store_l2_cache_mode::NOTALLOC_CLEAN);
                });
#else
                copy_ub_to_gm(norm_args.new_residual.index(sub_m_idx, h_idx).ptr(),
                              ub_new_residual_stage.ptr(), sub_actual_m * kNumRoutes, BLOCK_H,
                              SHAPE_H * sizeof(bfloat16_t), asc_store_l2_cache_mode::NOTALLOC_CLEAN);
#endif
                asc_lock(PIPE_MTE3, kUBYBF16BufOffset + ub_y_bf16_stage_idx);
                copy_ub_to_gm(norm_args.y_bf16.index(sub_m_idx, h_idx).ptr(), ub_y_bf16_stage.ptr(),
                              sub_actual_m, BLOCK_H, SHAPE_H * sizeof(bfloat16_t), asc_store_l2_cache_mode::NORMAL_LAST_VICTIM);
                asc_unlock(PIPE_MTE3, kUBYBF16BufOffset + ub_y_bf16_stage_idx);
                asc_unlock(PIPE_MTE3, kUBNewResidualBufOffset + ub_new_residual_stage_idx);
                set_intra_block(PIPE_MTE3, sub_idx, kIntraUBNewResidualFlagOffset + ub_new_residual_stage_idx);
            }

            // Advance stages for every block, including empty AIV subblocks
            ub_x_stage_idx = (ub_x_stage_idx + 1) % kNumUBXStages;
            ub_new_residual_stage_idx = (ub_new_residual_stage_idx + 1) % kNumUBNewResidualStages;
            l1_new_residual_stage_idx = (l1_new_residual_stage_idx + 1) % kNumL1NewResidualStages;
            ub_new_residual_nz_stage_idx = (ub_new_residual_nz_stage_idx + 1) % kNumUBNewResidualNZStages;
            ub_y_bf16_stage_idx = (ub_y_bf16_stage_idx + 1) % kNumUBYBF16Stages;
        };

        for (uint32_t stage_idx = 0; stage_idx < kNumUBXStages; ++ stage_idx)
            prefetch_x_coeff_gm2ub(prefetch_x_m_block_idx, prefetch_x_h_idx);
        epilogue.initialize();

        for (uint32_t m_block_base_idx = 0; m_block_base_idx < num_m_blocks; m_block_base_idx += m_blocks_per_chunk) {
            const uint32_t m_block_end_idx = min(num_m_blocks, m_block_base_idx + m_blocks_per_chunk);
            const uint32_t m_block_begin_idx = m_block_base_idx + core_idx_in_k_split;
            const uint32_t num_m_blocks_in_core = m_block_begin_idx < m_block_end_idx
                ? ceil_div(m_block_end_idx - m_block_begin_idx, aic_cores_per_split) : 0;
            uint32_t num_completed_main_steps = 0;
            const uint32_t num_main_steps = num_m_blocks_in_core * ((h_end_idx - h_begin_idx) / BLOCK_H);
            if (m_block_begin_idx < m_block_end_idx) {
                for (uint32_t h_idx = h_begin_idx; h_idx < h_end_idx; h_idx += BLOCK_H) {
                    // Trailing-AIV batches have one chunk; other batches interleave completed-chunk NQ
                    for (uint32_t m_block_idx = m_block_begin_idx; m_block_idx < m_block_end_idx; m_block_idx += aic_cores_per_split) {
                        prefetch_prepare_x_coeff(m_block_base_idx, m_block_idx, h_idx);
                        // Keep one main step between NQ admission and computation
                        if (not kMixOnTailAIVs and num_completed_main_steps != kNumMainStepsBeforeNorm)
                            epilogue.step();
                        process_new_residual_ub2gm_ub2l1(m_block_base_idx, m_block_idx, h_idx);
                        prefetch_x_coeff_gm2ub(prefetch_x_m_block_idx, prefetch_x_h_idx);

                        // Delay the previous-chunk NQ handoff until Post/Prenorm has started
                        ++ num_completed_main_steps;
                        if (not kMixOnTailAIVs and m_block_base_idx > 0 and num_completed_main_steps == kNumMainStepsBeforeNorm)
                            epilogue.prepare();
                    }
                }
            }

            // Short or idle chunks still consume the previous-chunk notification exactly once
            if (not kMixOnTailAIVs and m_block_base_idx > 0 and num_main_steps < kNumMainStepsBeforeNorm) {
                epilogue.prepare();
            }

            // Store HC/RMS statistics per AIV subblock, including the final block's workspace padding
            const uint32_t sub_m_idx = m_block_begin_idx * BLOCK_M + sub_m_offset;
            const uint32_t num_sqr_sum_m_blocks = sub_m_idx < shape_m ?
                min(num_m_blocks_in_core, ceil_div(shape_m - sub_m_idx, sqr_sum_m_stride)) : 0;
            if (num_sqr_sum_m_blocks > 0) {
                asc_unlock(PIPE_V, kUBSqrSumBufOffset);
                asc_lock(PIPE_MTE3, kUBSqrSumBufOffset);
                if (sqr_sum_m_stride % kWorkspaceBlockM == 0 || num_sqr_sum_m_blocks == 1) {
                    const uint64_t workspace_m_idx = get_workspace_m_idx<kNumKSplits, SUB_BLOCK_M>(sub_m_idx, k_split_idx);
                    asc_copy_ub2gm_align(gm_sqr_sum.index(workspace_m_idx, 0).ptr(), ub_hc_sqr_sum.ptr(),
                                         num_sqr_sum_m_blocks, SUB_BLOCK_M * sizeof(float),
                                         asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                                         sqr_sum_gm_stride, ub_hc_sqr_sum.size_per_stage());
                } else {
                    // Each HC workspace group interleaves all K splits every 64 rows.
                    for (uint32_t block = 0; block < num_sqr_sum_m_blocks; ++block) {
                        const uint32_t row = sub_m_idx + block * sqr_sum_m_stride;
                        const uint64_t workspace_m_idx = get_workspace_m_idx<kNumKSplits, SUB_BLOCK_M>(row, k_split_idx);
                        asc_copy_ub2gm_align(gm_sqr_sum.index(workspace_m_idx, 0).ptr(), ub_hc_sqr_sum[block].ptr(),
                                             1, SUB_BLOCK_M * sizeof(float),
                                             asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 0, 0);
                    }
                }
                const uint64_t rms_workspace_m_idx =
                    sub_m_idx / kRMSSqrSumBlockM * kRMSSqrSumBlockM * kNumKSplits + k_split_idx * kRMSSqrSumBlockM + sub_m_idx % kRMSSqrSumBlockM;
                asc_copy_ub2gm_align(gm_rms_sqr_sum.index(rms_workspace_m_idx, 0).ptr(), ub_rms_sqr_sum.ptr(), num_sqr_sum_m_blocks,
                                     SUB_BLOCK_M * sizeof(float), asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                                     sqr_sum_gm_stride, ub_rms_sqr_sum.size_per_stage());
            }

            // Norm needs only AIV Y/statistics; final Prenorm FIX can overlap its drain
            if (m_block_base_idx + m_blocks_per_chunk >= num_m_blocks)
                asc_sync_inter_arrive(PIPE_MTE3, kFFTSChunkFlagOffset + kNumChunkStages);

            // Join local FIX completion before publishing this chunk's GEMM and statistics
            asc_sync_intra_wait(PIPE_MTE3, kIntraPrenormFlagOffset + chunk_stage_idx);
            set_intra_block(PIPE_MTE3, sub_idx, kIntraPrenormFlagOffset + chunk_stage_idx);
            asc_sync_inter_arrive(PIPE_MTE3, kFFTSChunkFlagOffset + chunk_stage_idx);
            chunk_stage_idx = (chunk_stage_idx + 1) % kNumChunkStages;
            if (num_sqr_sum_m_blocks > 0)
                asc_unlock(PIPE_MTE3, kUBSqrSumBufOffset);

            if constexpr (not kMixOnTailAIVs)
                epilogue.step();
        }

        // Admit the final chunk and finish all remaining epilogue work
        epilogue.drain_steps();
        epilogue.drain_flags();
    }
    asc_set_atomic_none();
}

} // namespace deep_gemm::mega_mhc

namespace {

using namespace deep_gemm::layout::mega_mhc;

// The mixed entries insert inputs before the HC outputs.
// Only the gate appends results before the window offsets and mode.
#if defined(MHC_PREFILL_GATE)
constexpr int kExtraInputs = 2;
constexpr int kGateResults = 3;
#elif defined(MHC_PREFILL_REUSE)
constexpr int kExtraInputs = 14;
constexpr int kGateResults = 0;
#elif defined(MHC_QKV)
constexpr int kExtraInputs = 6;
constexpr int kGateResults = 0;
#elif defined(MEGA_MHC_FFN)
// Twelve expert tensors follow the four gate inputs. Routes stay in scratch.
constexpr int kExtraInputs = 16;
constexpr int kGateResults = 0;
#elif defined(MHC_REPLAY)
constexpr int kExtraInputs = 1;
constexpr int kGateResults = 0;
constexpr int kReplayRows = 9;
constexpr int kReplayResidual = kReplayRows + 1;
constexpr int kQuery = kReplayResidual + 8;
constexpr int kEncoderCount = kQuery + 1;
constexpr int kDecoderCount = kEncoderCount + 1;
#elif defined(MEGA_MHC_GATE)
constexpr int kExtraInputs = 4;
constexpr int kGateResults = 2;
#else
constexpr int kExtraInputs = 0;
constexpr int kGateResults = 0;
#endif
constexpr int kHcOffsets = 16 + kExtraInputs + kGateResults;
constexpr int kHcWorkspace = 15 + kExtraInputs;
#if defined(MHC_PREFILL_REUSE)
constexpr int kHcScales = kHcWorkspace;
#else
constexpr int kHcScales = 16 + kExtraInputs;
#endif

__aicore__ inline bool is_moe_window(__gm__ int64_t* slots) {
#if defined(MHC_QKV) || defined(MHC_REPLAY)
    return false;
#else
    return slots[kHcOffsets + 2] != 0;
#endif
}

__aicore__ inline __gm__ Tensor* mhc_tensor(__gm__ int64_t* slots, int index) {
    return reinterpret_cast<__gm__ Tensor*>(slots[index]);
}

template <typename T>
__aicore__ inline __gm__ T* mhc_data(__gm__ int64_t* slots, int index) {
    auto* tensor = reinterpret_cast<__gm__ Tensor*>(slots[index]);
    return reinterpret_cast<__gm__ T*>(tensor->buffer.addr) + tensor->start_offset;
}

__aicore__ inline __gm__ float* mhc_workspace(__gm__ int64_t* slots) {
#if defined(MHC_PREFILL_REUSE)
    // The first 80 rows hold the MX scale pairs, followed by aligned HC scratch.
    const auto pitch = mhc_tensor(slots, kHcScales)->shapes[1];
    return reinterpret_cast<__gm__ float*>(mhc_data<uint16_t>(slots, kHcScales) + (5120 / 64) * pitch);
#else
    return mhc_data<float>(slots, kHcWorkspace);
#endif
}

__aicore__ __attribute__((always_inline)) inline KernelArgs make_kernel_args(__gm__ int64_t* slots, uint32_t rows) {
    constexpr uint32_t hidden = 5120;
#if defined(__DAV_CUBE__)
    return KernelArgs{
        .gm_residual = {4 * hidden, uintptr_t(mhc_data<bfloat16_t>(slots, 1))},
        .gm_fn = {4 * hidden, uintptr_t(mhc_data<float>(slots, 5))},
        .workspace = mhc_workspace(slots),
        .norm_args = {
            .shape_m = rows,
            .weight = {0, 0},
            .new_residual = {0, 0},
            .eps = 0.0f,
            .scale = 0.0f,
            .y_bf16 = {0, 0},
            .y_fp8 = {0, 0},
            .y_sf = {0, 0},
            .y_sf_stride = 0,
        },
        .gm_layer_input = {0, 0},
        .gm_shifted_prev_mix = {0, 0},
        .gm_post_mix = {0, 0},
        .gm_comb_res_mix = {0, 0},
        .mix_args = {
            .scales = {0, 0},
            .bases = {0, 0},
            .new_prev_mix = {0, 0},
            .new_post_mix = {0, 0},
            .new_comb_res_mix = {0, 0},
            .hc_norm_eps = 0.0f,
            .hc_pre_eps = 0.0f,
            .hc_post_scale = 0.0f,
            .sinkhorn_eps = 0.0f,
            .num_sinkhorn_iters = 0,
        },
    };
#else
    constexpr float eps = 1e-6f;
    const bool moe_input = is_moe_window(slots);
    const int residual_slot = (moe_input ? 10 : 9) + kExtraInputs;
    const uint32_t scale_pitch = moe_input
        ? hidden / 64
        : static_cast<uint32_t>(mhc_tensor(slots, kHcScales)->shapes[1]);
    const auto* output_base = mhc_data<uint8_t>(slots, (moe_input ? 9 : 13) + kExtraInputs);
    const auto fp8_addr = reinterpret_cast<uintptr_t>(output_base) + (moe_input ? slots[kHcOffsets] : 0);
    const auto sf_addr = moe_input ? reinterpret_cast<uintptr_t>(output_base) + slots[kHcOffsets + 1]
                                   : reinterpret_cast<uintptr_t>(mhc_data<uint16_t>(slots, kHcScales));
    return KernelArgs{
        .gm_residual = {4 * hidden, uintptr_t(mhc_data<bfloat16_t>(slots, 1))},
        .gm_fn = {4 * hidden, 0},
        .workspace = mhc_workspace(slots),
        .norm_args = {
            .shape_m = rows,
            .weight = {hidden, uintptr_t(mhc_data<bfloat16_t>(slots, 8))},
            .new_residual = {4 * hidden, uintptr_t(mhc_data<bfloat16_t>(slots, residual_slot))},
            .eps = eps,
            .scale = 1.0f,
            .y_bf16 = {hidden, uintptr_t(mhc_data<bfloat16_t>(slots, 14 + kExtraInputs))},
            .y_fp8 = {hidden, fp8_addr},
            .y_sf = {hidden / 64, sf_addr},
            .y_sf_stride = scale_pitch,
        },
        .gm_layer_input = {hidden, uintptr_t(mhc_data<bfloat16_t>(slots, 0))},
        .gm_shifted_prev_mix = {4, uintptr_t(mhc_data<float>(slots, 2))},
        .gm_post_mix = {4, uintptr_t(mhc_data<float>(slots, 3))},
        .gm_comb_res_mix = {4, uintptr_t(mhc_data<float>(slots, 4)), 16},
        .mix_args = {
            .scales = {3, uintptr_t(mhc_data<float>(slots, 6))},
            .bases = {24, uintptr_t(mhc_data<float>(slots, 7))},
            .new_prev_mix = {4, uintptr_t(mhc_data<float>(slots, residual_slot + 1))},
            .new_post_mix = {4, uintptr_t(mhc_data<float>(slots, residual_slot + 2))},
            .new_comb_res_mix = {4, uintptr_t(mhc_data<float>(slots, residual_slot + 3)), 16},
            .hc_norm_eps = eps,
            .hc_pre_eps = eps,
            .hc_post_scale = 2.0f,
            .sinkhorn_eps = eps,
            .num_sinkhorn_iters = 20,
        },
    };
#endif
}

template <bool kRowMajor, uint32_t NormH, uint32_t CoeffStages, uint32_t EpilogueM, bool MixOnTail, uint32_t MainM,
          uint32_t kFixedWorkers = 0>
__aicore__ __attribute__((noinline)) void launch(
    __gm__ int64_t* slots, uint32_t rows, uint32_t worker, uint32_t lane, uint32_t workers
) {
    using deep_gemm::mega_mhc::mega_mhc_kernel;
#ifdef MHC_FIXED_ROWS
    rows = MHC_FIXED_ROWS;
#endif
    // The active row count selects one HC specialization. Prefetch the
    // next eight 2 KiB instruction blocks of that specialization on A5.
    const int64_t pc = asc_get_program_counter() & 0xFFFFFFFFFFFF;
    asc_icache_preload(reinterpret_cast<void*>(pc), 8);
#ifdef MHC_REPLAY
    KernelArgs args = make_kernel_args(slots, rows);
    ReplayPlan replay;
    replay.indices = mhc_data<int32_t>(slots, kReplayRows);
    replay.rows = rows;
    replay.count = uint32_t(slots[kDecoderCount]);
    replay.query = {5120, uintptr_t(mhc_data<bfloat16_t>(slots, kQuery))};
    replay.build();
    args.replay = &replay;
#else
    const KernelArgs args = make_kernel_args(slots, rows);
#endif
    if (rows % MainM == 0) {
        mega_mhc_kernel<20480, NormH, CoeffStages, kRowMajor, true, true, EpilogueM, MixOnTail, MainM, MixOnTail, true, kFixedWorkers>(
            args, worker, lane, workers);
    } else {
        mega_mhc_kernel<20480, NormH, CoeffStages, kRowMajor, true, true, EpilogueM, MixOnTail, MainM, MixOnTail, false, kFixedWorkers>(
            args, worker, lane, workers);
    }
    // ACL retires the hardware invocation per launch. The persistent runtime
    // reuses its mixed-task events, so consume the remaining buffer credits.
#if defined(__DAV_CUBE__)
    deep_gemm::wait_intra_blocks<PIPE_FIX, 2, 5>(0);
    deep_gemm::wait_intra_blocks<PIPE_FIX, 2, 5>(1);
#else
    deep_gemm::wait_intra_blocks<PIPE_MTE3, 5, 0>(lane);
#endif
}

#if defined(MHC_REPLAY) && defined(__DAV_VEC__)
// ceil(log2(1e-4 / 448)) + 127 = 105 for an all-zero MXFP8 group.
__simd_vf__ inline void vf_init_zero_scales(__ubuf__ uint16_t* dst) {
    vector_uint16_t scales;
    const auto mask = asc_create_mask_b16(PAT_ALL);
    asc_duplicate_scalar(scales, uint16_t(0x6969), mask);
    for (uint32_t i = 0; i < 80 * 16; i += 128)
        asc_storealign(dst + i, scales, mask);
}

// Write padding after the live stores. Negative decoder positions are holes,
// while past the decoder count only the three coefficient buffers are defined.
__aicore__ inline void clear_replay_padding(__gm__ int64_t* slots, uint32_t rows) {
    using deep_gemm::copy_ub_to_gm;
    constexpr uint32_t hidden = 5120;
    constexpr uint32_t group = 128;
    const uint32_t count = slots[kDecoderCount];
    const uint32_t capacity = mhc_tensor(slots, kQuery)->shapes[0];
    const uint32_t id = get_block_idx(slots) * 2 + get_sub_block_id(slots);
    const uint32_t stride = get_block_num(slots) * 2;
    auto* indices = mhc_data<int32_t>(slots, kReplayRows);
    auto* pre = mhc_data<float>(slots, kReplayResidual + 1);
    auto* post = mhc_data<float>(slots, kReplayResidual + 2);
    auto* mix = mhc_data<float>(slots, kReplayResidual + 3);
    auto* zero = reinterpret_cast<__ubuf__ bfloat16_t*>(0);
    auto* zeros = reinterpret_cast<__ubuf__ float*>(zero);
    auto* zero_sf = reinterpret_cast<__ubuf__ uint16_t*>(zero + hidden);
    deep_gemm::mega_mhc::vf_init_post_coeff<hidden>(zero);
    vf_init_zero_scales(zero_sf);
    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
    const auto clear_mix = [&](uint32_t dst, uint32_t length) __aicore__ {
        copy_ub_to_gm(pre + dst * 4, zeros, 1, length * 4, 0);
        copy_ub_to_gm(post + dst * 4, zeros, 1, length * 4, 0);
        copy_ub_to_gm(mix + dst * 16, zeros, 1, length * 16, 0);
    };
    for (uint32_t dst = id; dst < count; dst += stride) {
        if (static_cast<uint32_t>(indices[dst]) >= rows) {
            copy_ub_to_gm(mhc_data<bfloat16_t>(slots, kQuery) + dst * hidden, zero, 1, hidden, 0);
            copy_ub_to_gm(mhc_data<uint8_t>(slots, kReplayResidual + 4) + dst * hidden,
                          reinterpret_cast<__ubuf__ uint8_t*>(zero), 1, hidden, 0);
            asc_copy_ub2gm_align(mhc_data<uint16_t>(slots, kHcScales) + dst, zero_sf, hidden / 64, sizeof(uint16_t),
                                 asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
                                 mhc_tensor(slots, kHcScales)->shapes[1] * sizeof(uint16_t), 32);
            for (uint32_t route = 0; route < kNumRoutes; ++route)
                copy_ub_to_gm(mhc_data<bfloat16_t>(slots, kReplayResidual) + (dst * kNumRoutes + route) * hidden,
                              zero, 1, hidden, 0);
            clear_mix(dst, 1);
        }
    }
    for (uint32_t dst = count + id * group; dst < capacity; dst += stride * group)
        clear_mix(dst, min(group, capacity - dst));
    asc_sync_pipe(PIPE_ALL);
}
#endif

__aicore__ inline uint32_t busiest_rows(uint32_t rows, uint32_t tile, uint32_t aic_cores_per_split) {
    const auto chunk = aic_cores_per_split * tile;
    return rows / chunk * tile + min(rows % chunk, tile);
}

template <bool kRowMajor, uint32_t kFixedWorkers = 0>
__aicore__ inline void dispatch(
    __gm__ int64_t* slots, uint32_t rows, uint32_t worker, uint32_t lane, uint32_t workers
) {
    const uint32_t eff_workers = kFixedWorkers != 0 ? kFixedWorkers : workers;
    const uint32_t aic_cores_per_split = eff_workers / kNumKSplits;
    const uint32_t tokens_per_chunk = kNumTokensPerAIC * aic_cores_per_split;
    // Apply the full-chip tuning thresholds to the same work per K-split core.
    const uint32_t tuning_rows = deep_gemm::ceil_div(rows * (deep_gemm::kNumAICores / kNumKSplits), aic_cores_per_split);
    // A small prefix needs at most two M16 tiles per K split. Avoid
    // processing the unused half of the M32 post and normalization tile.
    const bool use_m16 = tuning_rows <= 24 ||
                         busiest_rows(rows, 32, aic_cores_per_split) -
                             busiest_rows(rows, 16, aic_cores_per_split) >= 16;
    if (tuning_rows <= 80) {
        if (use_m16)
            launch<kRowMajor, 1024, 1, 8, true, 16, kFixedWorkers>(slots, rows, worker, lane, workers);
        else
            launch<kRowMajor, 1024, 1, 8, true, 32, kFixedWorkers>(slots, rows, worker, lane, workers);
    } else if (tuning_rows <= 96) {
        launch<kRowMajor, 1280, 1, 8, true, 32, kFixedWorkers>(slots, rows, worker, lane, workers);
    } else if (tuning_rows <= 128) {
        launch<kRowMajor, 1024, 1, 16, true, 32, kFixedWorkers>(slots, rows, worker, lane, workers);
    } else if (tuning_rows < 160) {
        launch<kRowMajor, 1024, 2, 16, true, 32, kFixedWorkers>(slots, rows, worker, lane, workers);
    } else if (tuning_rows == 160) {
        launch<kRowMajor, 1024, 3, 16, true, 16, kFixedWorkers>(slots, rows, worker, lane, workers);
    } else if (tuning_rows <= 192) {
        launch<kRowMajor, 1280, 3, 16, true, 16, kFixedWorkers>(slots, rows, worker, lane, workers);
    } else {
        switch (deep_gemm::ceil_div(min(rows, tokens_per_chunk), aic_cores_per_split * 32)) {
            case 2: launch<kRowMajor, 1280, 2, 16, false, 32, kFixedWorkers>(slots, rows, worker, lane, workers); break;
            case 3: launch<kRowMajor, 1280, 3, 16, false, 32, kFixedWorkers>(slots, rows, worker, lane, workers); break;
            case 4: launch<kRowMajor, 1280, 4, 16, false, 32, kFixedWorkers>(slots, rows, worker, lane, workers); break;
            case 5: launch<kRowMajor, 1280, 5, 16, false, 32, kFixedWorkers>(slots, rows, worker, lane, workers); break;
            case 6: launch<kRowMajor, 1280, 6, 16, false, 32, kFixedWorkers>(slots, rows, worker, lane, workers); break;
            case 7: launch<kRowMajor, 1280, 7, 16, false, 32, kFixedWorkers>(slots, rows, worker, lane, workers); break;
            default: launch<kRowMajor, 1280, 8, 16, false, 32, kFixedWorkers>(slots, rows, worker, lane, workers); break;
        }
    }
}

} // namespace

__aicore__ inline void normalize_mhc(__gm__ int64_t* slots, uint32_t rows) {
    constexpr uint32_t hidden = 5120;
#ifdef MEGA_MHC_FFN
    constexpr bool moe_input = true;
#else
    const bool moe_input = is_moe_window(slots);
#endif
    if (moe_input) {
        // The payload and scale regions belong to a fixed-capacity window.
        const int64_t payload_bytes = slots[kHcOffsets + 1] - slots[kHcOffsets];
        if (payload_bytes < 0 || static_cast<uint64_t>(rows) * hidden > static_cast<uint64_t>(payload_bytes))
            trap();
    } else if ((rows + 3) / 4 * 4 > static_cast<uint32_t>(mhc_tensor(slots, kHcScales)->shapes[1])) {
        trap();
    }
    const auto ctrl = get_ctrl();
    const uint32_t worker = get_block_idx(slots);
    uint32_t lane = 0;
#if defined(__DAV_VEC__)
    lane = get_sub_block_id(slots);
#endif
#ifdef MHC_FIXED_ROWS
    constexpr uint32_t workers = deep_gemm::kNumAICores;
    if (rows != MHC_FIXED_ROWS || get_block_num(slots) != workers)
        trap();
    rows = MHC_FIXED_ROWS;
#else
    const uint32_t workers = get_block_num(slots);
#endif
    const uint32_t compute_workers = workers - workers % kNumKSplits;
    // All lanes require at least one complete K-split group.
    if (compute_workers == 0)
        trap();
    if (worker < compute_workers) {
#ifdef MHC_REPLAY
        // A fixed M32/M16 producer/consumer pair shares the source-tile replay plan.
        if (compute_workers == deep_gemm::kNumAICores)
            launch<false, 1280, 8, 16, false, 32, deep_gemm::kNumAICores>(slots, rows, worker, lane, compute_workers);
        else
            launch<false, 1280, 8, 16, false, 32, 0>(slots, rows, worker, lane, compute_workers);
#else
#if defined(__DAV_CUBE__)
        // Scale layout affects only the AIV quantization store; share one Cube instantiation.
        if (compute_workers == deep_gemm::kNumAICores)
            dispatch<false, deep_gemm::kNumAICores>(slots, rows, worker, lane, compute_workers);
        else
            launch<false, 1280, 8, 16, false, 32, 0>(slots, rows, worker, lane, compute_workers);
#else
        if (compute_workers == deep_gemm::kNumAICores) {
            if (moe_input)
                dispatch<true, deep_gemm::kNumAICores>(slots, rows, worker, lane, compute_workers);
            else
                dispatch<false, deep_gemm::kNumAICores>(slots, rows, worker, lane, compute_workers);
        } else {
            if (moe_input)
                launch<true, 1280, 8, 16, false, 32, 0>(slots, rows, worker, lane, compute_workers);
            else
                launch<false, 1280, 8, 16, false, 32, 0>(slots, rows, worker, lane, compute_workers);
        }
#endif
#endif
#if defined(__DAV_VEC__)
    } else {
        // FFTS waits cover the whole launch, including lanes without a K partition.
        asc_init();
        const uint32_t tokens_per_chunk = kNumTokensPerAIC * (compute_workers / kNumKSplits);
        const uint32_t chunks = deep_gemm::ceil_div(rows, tokens_per_chunk);
        for (uint32_t chunk = 0; chunk < chunks; ++chunk) {
            const uint32_t flag = kFFTSChunkFlagOffset + chunk % kNumChunkStages;
            if (chunk + 1 == chunks)
                asc_sync_inter_arrive(PIPE_MTE3, kFFTSChunkFlagOffset + kNumChunkStages);
            asc_sync_inter_arrive(PIPE_MTE3, flag);
            asc_sync_inter_wait(PIPE_MTE2, flag);
        }
        asc_sync_inter_wait(PIPE_MTE2, kFFTSChunkFlagOffset + kNumChunkStages);
#endif
    }
    asc_sync_pipe(PIPE_ALL);
#if defined(__DAV_VEC__)
    if (moe_input) dsb(DSB_DDR);
#endif
    set_ctrl(ctrl);
}

#if defined(MHC_QKV) || defined(MEGA_MHC_GATE) || defined(MHC_PREFILL_GATE)
constexpr unsigned kProjectionRowsReady = 11;
constexpr unsigned kProjectionInputReady = 12;
#if defined(MHC_PREFILL_REUSE)
#include "prefill_reuse_qkv.hpp"
#elif defined(MHC_QKV)
#include "qkv.cpp"
#else
#include "mega_gate.cpp"
#endif
#endif

#ifdef MHC_PREFILL_GATE
__aicore__ inline void project_prefill_gate(__gm__ int64_t* slots, uint32_t rows) {
    using namespace deepseek_v41_gate;
    // Slots 9 and 10 are the extra inputs. Partial scores and routes follow HC scratch.
    static_assert(ActiveConfig::Large && ActiveConfig::InputExperts == 384);
    static_assert(kHcWorkspace == 17 && kHcOffsets == 21);
    static_assert(MHC_FIXED_ROWS > 0 && MHC_FIXED_ROWS % (ActiveConfig::WaveRows * 2) == 0);
    const auto ctrl = get_ctrl();
    const int worker = get_block_idx(slots);
    auto* partials = mhc_data<float>(slots, kHcWorkspace + 1);
    set_atomic_none();
#ifdef __DAV_CUBE__
    set_ctrl(sbitset0(ctrl, pto::MAD_MODE_BIT));
    auto* act = mhc_tensor(slots, kHcWorkspace - 1);
    auto* gate = mhc_tensor(slots, 9);
    using G = CubeGate<ActiveConfig>;
    constexpr int width = ActiveConfig::Hidden;
    if (RowStride(act) != width || RowStride(gate) != width) trap();
    G::Project<true>(TensorData<bfloat16_t>(act), TensorData<bfloat16_t>(gate), partials,
                     rows, rows, rows, worker, {width, width});
#else
    const int sub = get_sub_block_id(slots);
    asc_sync_intra_arrive(PIPE_MTE3, kProjectionInputReady + 16 * sub);
    set_mask_norm();
    set_vector_mask(-1, -1);
    set_ctrl(sbitset1(ctrl, 60));
    auto* bias = mhc_tensor(slots, 10);
    auto* indices = mhc_tensor(slots, 19);
    auto* weights = mhc_tensor(slots, 20);
    deepseek_v41_gate_aiv::Route<ActiveConfig>(
        TensorData<float>(bias), partials, TensorData<int32_t>(indices),
        TensorData<float>(weights), rows, rows, bias->shapes[0], worker * 2 + sub, RowStride(bias),
        RowStride(indices), RowStride(weights));
#endif
    pipe_barrier(PIPE_ALL);
    set_ctrl(ctrl);
}
#endif

#if defined(MEGA_MHC_FFN)
__aicore__ inline void prepare_ffn_routes(__gm__ int64_t* slots) {
#else
extern "C" __aicore__ void kernel_entry(__gm__ int64_t* slots) {
#endif
    // Empty launches skip both sides of the normalization-to-projection handoff.
    const auto* prev_tensor = mhc_tensor(slots, 0);
    const auto* res_tensor = mhc_tensor(slots, 1);
    const uint32_t prev_rows = static_cast<uint32_t>(prev_tensor->shapes[0]);
    const uint32_t res_rows = static_cast<uint32_t>(res_tensor->shapes[0]);
#ifdef MHC_REPLAY
    const uint32_t rows = slots[kEncoderCount];
    const uint32_t count = slots[kDecoderCount];
    if (rows > ReplayPlan::kMaxRows || rows > prev_rows || rows > res_rows ||
        count > mhc_tensor(slots, kQuery)->shapes[0] || count > mhc_tensor(slots, kReplayRows)->shapes[0] ||
        count > mhc_tensor(slots, kHcScales)->shapes[1])
        trap();
    if (rows > 0)
        normalize_mhc(slots, rows);
#if defined(__DAV_VEC__)
    clear_replay_padding(slots, rows);
#endif
#else
    const uint32_t rows = prev_rows < res_rows ? prev_rows : res_rows;
#ifdef MHC_PREFILL_REUSE
    // Every cluster must own a Q-B column tile to participate in its barrier.
    if (get_block_num(slots) > deep_gemm::kNumAICores || prefill_reuse::active_rows(slots) > rows)
        trap();
#endif
    if (rows == 0)
        return;
    normalize_mhc(slots, rows);
#endif
#ifdef MHC_PREFILL_GATE
    project_prefill_gate(slots, rows);
#endif
#if defined(MHC_QKV) || defined(MEGA_MHC_GATE)
#if defined(__DAV_VEC__)
    // Publish all normalized rows before projection reuses the HC workspace.
    asc_sync_inter_arrive(PIPE_MTE3, kProjectionRowsReady);
    asc_sync_inter_wait(PIPE_MTE3, kProjectionRowsReady);
    asc_sync_intra_arrive(PIPE_MTE3, kProjectionInputReady + 16 * get_sub_block_id(slots));
#endif
    // Prefetch the projection code after the normalization handoff.
    const int64_t projection_pc = asc_get_program_counter() & 0xFFFFFFFFFFFF;
    asc_icache_preload(reinterpret_cast<void*>(projection_pc), 4);
#if defined(MHC_PREFILL_REUSE)
    prepare_reuse_qkv(slots, prefill_reuse::prefix_rows(rows, get_block_num(slots)));
#elif defined(MHC_QKV)
    project_query(slots);
#else
    project_gate(slots);
#endif
#endif
}
