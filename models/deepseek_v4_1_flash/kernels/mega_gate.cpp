/*
Adapted from DeepGEMM-Ascend mega_gate (fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7).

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

// PyPTO entry adapter and descriptor bindings at the end of this file are
// Copyright (c) PyPTO Contributors under CANN Open Software License Agreement Version 2.0.

#define ASCENDC_DUMP 0
#define ASCENDC_TILING_KEY_VAR_IMPL 0
#include "tensor.h"
#include "intrinsic.h"

#include <cstdint>
#include <type_traits>
#include <utility>
#include <c_api/asc_simd.h>
#include <c_api/cube_compute/cube_compute.h>
#include <c_api/cache_ctrl/cache_ctrl.h>

namespace deep_gemm::mega_gate_pypto {

template <typename T1, typename T2>
__aicore__ constexpr auto ceil_div(T1 a, T2 b) -> decltype(a + b) { return (a + b - 1) / b; }

template <typename T1, typename T2>
__aicore__ constexpr auto aligned(T1 a, T2 b) -> decltype(a + b) { return (a + b - 1) / b * b; }

template <typename T>
__aicore__ constexpr T min_val(T a, T b) { return a < b ? a : b; }

inline constexpr uint32_t L1SizeBytes = 512 * 1024;
inline constexpr uint32_t L0ASizeBytes = 64 * 1024;
inline constexpr uint32_t L0BSizeBytes = 64 * 1024;
inline constexpr uint32_t L0CSizeBytes = 256 * 1024;
inline constexpr uint32_t UBSizeBytes = 256 * 1024;
inline constexpr uint32_t FRAC_MN = 16;
inline constexpr float kRouteScale = 1.5f;

template <typename T>
struct gm_ptr {
    uintptr_t addr;
    uint64_t stride_outer;
    uint64_t stride_batch;

    constexpr __aicore__ gm_ptr(uint64_t stride_outer, uintptr_t addr = 0, uint64_t stride_batch = 0)
        : addr(addr), stride_outer(stride_outer), stride_batch(stride_batch) {}

    template <typename U = T>
    __aicore__ __gm__ U* ptr() const {
        return reinterpret_cast<__gm__ U*>(addr);
    }

    constexpr __aicore__ gm_ptr index(uint64_t row, uint64_t col) const {
        gm_ptr r = *this;
        r.addr += sizeof(T) * (row * stride_outer + col);
        return r;
    }

    constexpr __aicore__ gm_ptr batch(uint64_t idx) const {
        gm_ptr r = *this;
        r.addr += idx * stride_batch * sizeof(T);
        return r;
    }
};

template <typename T, typename Dst> struct cvt_pointee { using type = Dst*; };
template <typename T, typename Dst> struct cvt_pointee<__cbuf__ T*, Dst> { using type = __cbuf__ Dst*; };
template <typename T, typename Dst> struct cvt_pointee<__ca__ T*, Dst> { using type = __ca__ Dst*; };
template <typename T, typename Dst> struct cvt_pointee<__cb__ T*, Dst> { using type = __cb__ Dst*; };
template <typename T, typename Dst> struct cvt_pointee<__cc__ T*, Dst> { using type = __cc__ Dst*; };
template <typename T, typename Dst> struct cvt_pointee<__ubuf__ T*, Dst> { using type = __ubuf__ Dst*; };

template <typename PtrT, typename ElemT>
struct operand_ptr {
    uintptr_t addr;
    const uint64_t shape_mn, shape_k;

    constexpr __aicore__ operand_ptr(uint64_t shape_mn, uint64_t shape_k, uintptr_t addr = 0)
        : addr(addr), shape_mn(shape_mn), shape_k(shape_k) {}

    template <typename U = ElemT>
    __aicore__ typename cvt_pointee<PtrT, U>::type ptr() const {
        return reinterpret_cast<typename cvt_pointee<PtrT, U>::type>(addr);
    }

    constexpr __aicore__ uint64_t size_per_stage() const { return shape_mn * shape_k * sizeof(ElemT); }
    constexpr __aicore__ uintptr_t offset(uint32_t n) const { return addr + n * size_per_stage(); }
    constexpr __aicore__ operand_ptr operator[](uint32_t i) const {
        return operand_ptr(shape_mn, shape_k, offset(i));
    }

    constexpr __aicore__ operand_ptr as_mad_aligned(uint64_t mn, uint64_t k) const {
        constexpr uint64_t frac_k = 32 / sizeof(ElemT);
        return operand_ptr(aligned(mn, FRAC_MN), aligned(k, frac_k), addr);
    }
};

template <typename PtrT, typename ElemT>
struct result_ptr {
    uintptr_t addr;
    const uint64_t shape_m, shape_n;

    constexpr __aicore__ result_ptr(uint64_t shape_m, uint64_t shape_n, uintptr_t addr = 0)
        : addr(addr), shape_m(shape_m), shape_n(shape_n) {}

    template <typename U = ElemT>
    __aicore__ typename cvt_pointee<PtrT, U>::type ptr() const {
        return reinterpret_cast<typename cvt_pointee<PtrT, U>::type>(addr);
    }

    constexpr __aicore__ uint64_t size_per_stage() const { return shape_m * shape_n * sizeof(ElemT); }
    constexpr __aicore__ uintptr_t offset(uint32_t n) const { return addr + n * size_per_stage(); }
    constexpr __aicore__ result_ptr operator[](uint32_t i) const {
        return result_ptr(shape_m, shape_n, offset(i));
    }

    constexpr __aicore__ result_ptr as_mad_aligned(uint64_t m, uint64_t n) const {
        return result_ptr(aligned(m, FRAC_MN), aligned(n, FRAC_MN), addr);
    }
};

template <typename T> using l1_ptr = operand_ptr<__cbuf__ T*, T>;
template <typename T> using l0a_ptr = operand_ptr<__ca__ T*, T>;
template <typename T> using l0b_ptr = operand_ptr<__cb__ T*, T>;
template <typename T> using l0c_ptr = result_ptr<__cc__ T*, T>;
template <typename T> using ub_ptr = result_ptr<__ubuf__ T*, T>;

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

__aicore__ inline void copy_gm_to_l1(
    l1_ptr<bfloat16_t> dst, gm_ptr<bfloat16_t> src,
    uint32_t actual_mn, uint32_t actual_k,
    asc_load_l2_cache_mode l2_ctrl
) {
    asc_set_gm2l1_nz_para(static_cast<uint64_t>(1) | (static_cast<uint64_t>(1) << 16) |
                          (static_cast<uint64_t>(dst.shape_mn) << 32));
    asc_copy_gm2l1_nd2nz(dst.ptr(), src.ptr(), src.stride_outer * sizeof(bfloat16_t),
                         l2_ctrl, actual_mn, actual_k, 0, false);
}

__aicore__ inline void copy_l1_to_l0a(l0a_ptr<bfloat16_t> dst, l1_ptr<bfloat16_t> src, uint64_t m_idx, uint64_t k_idx) {
    constexpr uint32_t frac_k = 32 / sizeof(bfloat16_t);
    asc_copy_l12l0a(dst.ptr(), src.ptr(), m_idx / FRAC_MN, k_idx / frac_k,
                    dst.shape_mn / FRAC_MN, dst.shape_k / frac_k,
                    src.shape_mn / FRAC_MN, dst.shape_mn / FRAC_MN);
}

__aicore__ inline void copy_l1_to_l0b(l0b_ptr<bfloat16_t> dst, l1_ptr<bfloat16_t> src, uint64_t n_idx, uint64_t k_idx) {
    constexpr uint32_t frac_k = 32 / sizeof(bfloat16_t);
    asc_copy_l12l0b(dst.ptr(), src.ptr(), n_idx / FRAC_MN, k_idx / frac_k,
                    dst.shape_mn / FRAC_MN, dst.shape_k / frac_k,
                    src.shape_mn / FRAC_MN, dst.shape_mn / FRAC_MN);
}

__aicore__ inline void copy_l0c_to_gm(
    __gm__ float* dst, l0c_ptr<float> src,
    uint32_t m_elems, uint32_t n_elems,
    uint64_t dst_stride_elems
) {
    asc_set_l0c2gm_nz2nd(1, 0, 0);
    asc_copy_l0c2gm(dst, src.ptr(), n_elems, m_elems, dst_stride_elems, src.shape_m,
                    asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                    asc_unit_flag_mode::ENABLE_UPDATE, asc_quant_mode::NoQuant,
                    asc_relu_pre_mode::NONE, false, true, false, false);
}

template <typename T>
__aicore__ inline void copy_gm_to_ub_padded(
    ub_ptr<T> dst, gm_ptr<T> src,
    uint32_t valid_rows, uint32_t valid_cols,
    asc_load_l2_cache_mode l2_ctrl = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM
) {
    constexpr uint32_t kBlockElems = 32 / sizeof(T);
    const uint8_t right_padding = static_cast<uint8_t>((kBlockElems - valid_cols % kBlockElems) % kBlockElems);
    asc_copy_gm2ub_align(dst.ptr(), src.ptr(), valid_rows, valid_cols * sizeof(T),
                         0, right_padding, false, l2_ctrl,
                         src.stride_outer * sizeof(T), dst.shape_n * sizeof(T));
}

template <typename T>
__aicore__ inline void copy_ub_to_gm_rows(
    __gm__ T* dst, ub_ptr<T> src,
    uint32_t n_rows, uint32_t n_cols,
    uint64_t dst_stride_bytes
) {
    asc_copy_ub2gm_align(dst, src.ptr(), n_rows, n_cols * sizeof(T),
                         asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                         dst_stride_bytes, src.shape_n * sizeof(T));
}

#if defined(__DAV_VEC__)
__simd_callee__ inline vector_float load_biased_chunk(
    __ubuf__ const float* scores, __ubuf__ const float* bias, bool has_row_bias,
    uint32_t offset, uint32_t shape_n, vector_float negative_inf,
    vector_bool& eligible
) {
    const auto mask = asc_create_mask_b32(PAT_ALL);
    uint32_t remaining = shape_n - offset;
    eligible = asc_update_mask_b32(remaining);
    vector_float value;
    asc_loadalign(value, const_cast<__ubuf__ float*>(scores + offset));
    if (has_row_bias) {
        vector_float ranking_bias;
        asc_loadalign(ranking_bias, const_cast<__ubuf__ float*>(bias + offset));
        asc_add(value, value, ranking_bias, mask);
    }
    vector_bool valid_number;
    asc_eq(valid_number, value, value, eligible);
    asc_select(value, value, negative_inf, valid_number);
    return value;
}

__simd_callee__ inline void merge_topk_chunk(
    vector_float& maxima, vector_int32_t& cand, vector_bool& elig,
    vector_float v_next, vector_int32_t idx_next, vector_bool elig_next,
    vector_bool mask
) {
    vector_bool gt, not_elig, prefer_next;
    asc_gt(gt, v_next, maxima, mask);
    asc_not(not_elig, elig, mask);
    asc_or(prefer_next, gt, not_elig, mask);
    asc_and(prefer_next, prefer_next, elig_next, mask);
    asc_select(maxima, v_next, maxima, prefer_next);
    asc_select(cand, idx_next, cand, prefer_next);
    asc_or(elig, elig, elig_next, mask);
}

__simd_callee__ inline vector_int32_t commit_topk_winner(
    vector_float maxima, vector_int32_t cand, vector_bool elig,
    vector_int32_t lanes, vector_int32_t invalid, vector_bool mask,
    uint32_t topk_idx, vector_int32_t& result
) {
    vector_float maximum;
    vector_int32_t best_idx;
    vector_bool equal, output_slot;
    asc_reduce_max(maximum, maxima, elig);
    asc_duplicate(maximum, maximum, mask);
    asc_eq(equal, maxima, maximum, mask);
    asc_and(equal, equal, elig, mask);
    asc_select(best_idx, cand, invalid, equal);
    asc_reduce_min(best_idx, best_idx, mask);
    asc_duplicate(best_idx, best_idx, mask);
    asc_eq_scalar(output_slot, lanes, int32_t(topk_idx), mask);
    asc_select(result, best_idx, result, output_slot);
    return best_idx;
}

__simd_callee__ inline void retire_topk_winner(
    vector_bool& elig, vector_int32_t chunk_indices, vector_int32_t best_idx, vector_bool mask
) {
    vector_bool keep;
    asc_ne(keep, chunk_indices, best_idx, mask);
    asc_and(elig, elig, keep, mask);
}

__simd_callee__ inline vector_int32_t select_topk_inreg(
    __ubuf__ const float* scores, __ubuf__ const float* bias, bool has_row_bias,
    uint32_t shape_n, uint32_t num_topk
) {
    constexpr uint32_t kNumElements = sizeof(vector_float) / sizeof(float);
    const auto mask = asc_create_mask_b32(PAT_ALL);
    vector_int32_t lanes, invalid, result;
    vector_float negative_inf;
    asc_arange(lanes, 0);
    asc_duplicate_scalar(invalid, INT32_MAX);
    asc_duplicate_scalar(result, 0);
    asc_duplicate_scalar(negative_inf, -__builtin_inff());

    vector_bool e0;
    vector_float v0 = load_biased_chunk(scores, bias, has_row_bias, 0, shape_n, negative_inf, e0);
    if (shape_n <= kNumElements) {
        for (uint32_t topk_idx = 0; topk_idx < num_topk; ++topk_idx) {
            vector_int32_t best_idx = commit_topk_winner(v0, lanes, e0, lanes, invalid, mask, topk_idx, result);
            if (topk_idx + 1 < num_topk)
                retire_topk_winner(e0, lanes, best_idx, mask);
        }
        return result;
    }

    vector_int32_t idx1;
    vector_bool e1;
    asc_add_scalar(idx1, lanes, int32_t(kNumElements), mask);
    vector_float v1 = load_biased_chunk(scores, bias, has_row_bias, kNumElements, shape_n, negative_inf, e1);
    if (shape_n <= 2 * kNumElements) {
        for (uint32_t topk_idx = 0; topk_idx < num_topk; ++topk_idx) {
            vector_float maxima = v0;
            vector_int32_t cand = lanes;
            vector_bool elig = e0;
            merge_topk_chunk(maxima, cand, elig, v1, idx1, e1, mask);
            vector_int32_t best_idx = commit_topk_winner(maxima, cand, elig, lanes, invalid, mask, topk_idx, result);
            if (topk_idx + 1 < num_topk) {
                retire_topk_winner(e0, lanes, best_idx, mask);
                retire_topk_winner(e1, idx1, best_idx, mask);
            }
        }
        return result;
    }

    vector_int32_t idx2;
    vector_bool e2;
    asc_add_scalar(idx2, lanes, int32_t(2 * kNumElements), mask);
    vector_float v2 = load_biased_chunk(scores, bias, has_row_bias, 2 * kNumElements, shape_n, negative_inf, e2);
    if (shape_n <= 3 * kNumElements) {
        for (uint32_t topk_idx = 0; topk_idx < num_topk; ++topk_idx) {
            vector_float maxima = v0;
            vector_int32_t cand = lanes;
            vector_bool elig = e0;
            merge_topk_chunk(maxima, cand, elig, v1, idx1, e1, mask);
            merge_topk_chunk(maxima, cand, elig, v2, idx2, e2, mask);
            vector_int32_t best_idx = commit_topk_winner(maxima, cand, elig, lanes, invalid, mask, topk_idx, result);
            if (topk_idx + 1 < num_topk) {
                retire_topk_winner(e0, lanes, best_idx, mask);
                retire_topk_winner(e1, idx1, best_idx, mask);
                retire_topk_winner(e2, idx2, best_idx, mask);
            }
        }
        return result;
    }

    vector_int32_t idx3, idx4, idx5;
    vector_bool e3, e4, e5;
    vector_float v3, v4, v5;
    asc_add_scalar(idx3, lanes, int32_t(3 * kNumElements), mask);
    v3 = load_biased_chunk(scores, bias, has_row_bias, 3 * kNumElements, shape_n, negative_inf, e3);
    if (shape_n > 4 * kNumElements) {
        asc_add_scalar(idx4, lanes, int32_t(4 * kNumElements), mask);
        v4 = load_biased_chunk(scores, bias, has_row_bias, 4 * kNumElements, shape_n, negative_inf, e4);
    }
    if (shape_n > 5 * kNumElements) {
        asc_add_scalar(idx5, lanes, int32_t(5 * kNumElements), mask);
        v5 = load_biased_chunk(scores, bias, has_row_bias, 5 * kNumElements, shape_n, negative_inf, e5);
    }
    for (uint32_t topk_idx = 0; topk_idx < num_topk; ++topk_idx) {
        vector_float maxima = v0;
        vector_int32_t cand = lanes;
        vector_bool elig = e0;
        merge_topk_chunk(maxima, cand, elig, v1, idx1, e1, mask);
        merge_topk_chunk(maxima, cand, elig, v2, idx2, e2, mask);
        merge_topk_chunk(maxima, cand, elig, v3, idx3, e3, mask);
        if (shape_n > 4 * kNumElements)
            merge_topk_chunk(maxima, cand, elig, v4, idx4, e4, mask);
        if (shape_n > 5 * kNumElements)
            merge_topk_chunk(maxima, cand, elig, v5, idx5, e5, mask);
        vector_int32_t best_idx = commit_topk_winner(maxima, cand, elig, lanes, invalid, mask, topk_idx, result);
        if (topk_idx + 1 < num_topk) {
            retire_topk_winner(e0, lanes, best_idx, mask);
            retire_topk_winner(e1, idx1, best_idx, mask);
            retire_topk_winner(e2, idx2, best_idx, mask);
            retire_topk_winner(e3, idx3, best_idx, mask);
            if (shape_n > 4 * kNumElements)
                retire_topk_winner(e4, idx4, best_idx, mask);
            if (shape_n > 5 * kNumElements)
                retire_topk_winner(e5, idx5, best_idx, mask);
        }
    }
    return result;
}

template <uint32_t kOutStride>
__simd_vf__ inline void vf_score_and_select(
    __ubuf__ float* scores,
    __ubuf__ const float* bias,
    __ubuf__ int32_t* out_indices,
    __ubuf__ float* out_weights,
    uint32_t num_rows,
    uint32_t shape_n,
    uint32_t stride,
    uint32_t num_k_splits,
    uint32_t num_topk,
    uint32_t valid_bias_rows,
    uint32_t bias_is_2d
) {
    constexpr uint32_t kNumVectorElements = sizeof(vector_float) / sizeof(float);
    const auto mask = asc_create_mask_b32(PAT_ALL);
    uint32_t top_count = num_topk;
    const auto top_mask = asc_update_mask_b32(top_count);
    const int32_t stride_i32 = static_cast<int32_t>(stride);
    vector_float one, route_scale;
    asc_duplicate_scalar(one, 1.0f);
    asc_duplicate_scalar(route_scale, kRouteScale);

    for (uint32_t row_idx = 0; row_idx < num_rows; ++row_idx) {
        auto* row_scores = scores + row_idx * stride;
        #pragma clang loop unroll(disable)
        for (uint32_t expert_idx = 0; expert_idx < shape_n; expert_idx += kNumVectorElements) {
            vector_float value;
            auto* partial_ptr = scores + row_idx * num_k_splits * stride + expert_idx;
            asc_loadalign_postupdate(value, partial_ptr, stride_i32);
            #pragma clang loop unroll(disable)
            for (uint32_t split_idx = 1; split_idx < num_k_splits; ++split_idx) {
                vector_float partial;
                asc_loadalign_postupdate(partial, partial_ptr, stride_i32);
                asc_add(value, value, partial, mask);
            }
            vector_float a, t, p, negative, positive;
            vector_bool is_positive;
            asc_gt_scalar(is_positive, value, 0.0f, mask);
            asc_abs(a, value, mask);
            asc_mul_scalar(a, a, -0.5f, mask);
            asc_exp(a, a, mask);
            asc_mul(t, a, a, mask);
            asc_sub(t, one, t, mask);

            constexpr float kCoefficients[]{
                -0.0004226923920214176f, -8.536428504157811e-05f, 0.002192076062783599f,
                0.000292900949716568f, 0.004986039828509092f, 0.011144610121846199f,
                0.03287079185247421f, 0.11599518358707428f, 0.8325546383857727f};
            asc_duplicate_scalar(p, 0.000471802573883906f);
            #pragma clang loop unroll(full)
            for (const float c : kCoefficients) {
                vector_float coefficient;
                asc_duplicate_scalar(coefficient, c);
                asc_madd(p, t, coefficient, mask);
            }

            asc_mul(negative, a, p, mask);
            asc_relu(positive, value, mask);
            asc_mula(positive, negative, negative, mask);
            asc_sqrt(positive, positive, mask);
            asc_select(value, positive, negative, is_positive);
            uint32_t remaining = shape_n - expert_idx;
            asc_storealign(row_scores + expert_idx, value, asc_update_mask_b32(remaining));
        }
        asc_mem_bar(VST_VLD);

        const bool has_row_bias = bias_is_2d ? (row_idx < valid_bias_rows) : (valid_bias_rows > 0);
        const auto* row_bias = bias + (bias_is_2d ? row_idx * stride : 0);
        vector_int32_t selected = select_topk_inreg(row_scores, row_bias, has_row_bias, shape_n, num_topk);

        vector_float weights, denominator;
        vector_bool positive_sum;
        asc_gather(weights, row_scores, reinterpret_cast<vector_uint32_t&>(selected), top_mask);
        asc_reduce_sum(denominator, weights, top_mask);
        asc_duplicate(denominator, denominator, mask);
        asc_gt_scalar(positive_sum, denominator, 0.0f, mask);
        asc_select(denominator, denominator, one, positive_sum);
        asc_div(weights, weights, denominator, top_mask);
        asc_mul(weights, weights, route_scale, top_mask);

        asc_storealign(out_indices + row_idx * kOutStride, selected, top_mask);
        asc_storealign(out_weights + row_idx * kOutStride, weights, top_mask);
    }
}

template <uint32_t kWords>
__simd_vf__ inline void vf_zero_words(__ubuf__ int32_t* dst) {
    constexpr uint32_t kLanes = sizeof(vector_int32_t) / sizeof(int32_t);
    const auto mask = asc_create_mask_b32(PAT_ALL);
    vector_int32_t zeros;
    asc_duplicate_scalar(zeros, 0);
    #pragma unroll
    for (uint32_t i = 0; i < kWords; i += kLanes) {
        uint32_t rem = kWords - i;
        asc_storealign(dst + i, zeros, rem < kLanes ? asc_update_mask_b32(rem) : mask);
    }
}
#endif

constexpr PipeEvent<PIPE_MTE2, PIPE_MTE1> kL1Full{0};
constexpr PipeEvent<PIPE_MTE1, PIPE_MTE2> kL1Empty{0};
constexpr PipeEvent<PIPE_MTE1, PIPE_M> kL0AFull{0};
constexpr PipeEvent<PIPE_M, PIPE_MTE1> kL0AEmpty{0};
constexpr PipeEvent<PIPE_MTE1, PIPE_M> kL0BFull{2};
constexpr PipeEvent<PIPE_M, PIPE_MTE1> kL0BEmpty{2};
constexpr PipeEvent<PIPE_FIX, PIPE_M> kL0CEmpty{0};
constexpr PipeEvent<PIPE_MTE2, PIPE_V> kScoresFull{0};
constexpr PipeEvent<PIPE_V, PIPE_MTE3> kResultFull{0};
constexpr PipeEvent<PIPE_MTE3, PIPE_V> kTailReady{0};
constexpr PipeEvent<PIPE_MTE3, PIPE_MTE2> kBatchDone{0};

struct TilingConfig {
    uint32_t block_m;
    uint32_t block_n;
    uint32_t num_k_splits;
    uint32_t ks_shift;
    bool pipeline;
};

__aicore__ inline TilingConfig select_tiling(
    uint32_t active, uint32_t shape_n, uint32_t full_k,
    uint32_t num_cores, uint64_t scratch_elems
) {
    const uint32_t m_eff = active > 0 ? active : 1u;
    const uint32_t m_pad = (m_eff + 15u) & ~15u;
    const uint32_t n_pad = (shape_n + 15u) & ~15u;
    const uint32_t cores = num_cores > 0 ? num_cores : 1u;

    uint32_t ks_shift = (m_pad * n_pad > 32768u) ? 2u : 3u;
    while (ks_shift > 0u) {
        const uint32_t ks = 1u << ks_shift;
        const uint32_t shape_k = full_k >> ks_shift;
        if ((full_k & ((ks << 6) - 1u)) == 0u && shape_k >= 512u &&
            (active == 0u || (uint64_t(active) * n_pad << ks_shift) <= scratch_elems))
            break;
        --ks_shift;
    }
    const uint32_t ks = 1u << ks_shift;
    const uint32_t slots = (cores >> ks_shift) > 0u ? (cores >> ks_shift) : 1u;

    uint32_t bn = 16u;
    uint32_t nb = 1u;
    if (n_pad <= 16u) {
        bn = 16u;
        nb = 1u;
    } else if (n_pad <= 32u) {
        if (m_pad == 48u && slots >= 4u) {
            bn = 16u;
            nb = 2u;
        } else {
            bn = 32u;
            nb = 1u;
        }
    } else if (n_pad <= 48u) {
        if (m_pad <= 32u && slots >= 4u) {
            bn = 32u;
            nb = 2u;
        } else {
            bn = 48u;
            nb = 1u;
        }
    } else if (n_pad <= 64u) {
        if (m_pad <= 32u && slots >= 4u) {
            bn = 32u;
            nb = 2u;
        } else {
            bn = 64u;
            nb = 1u;
        }
    } else if (n_pad <= 96u) {
        if (m_pad < (slots << 4) && slots >= 2u) {
            bn = 48u;
            nb = 2u;
        } else {
            bn = 96u;
            nb = 1u;
        }
    } else if (n_pad <= 192u) {
        bn = (slots >= 4u && m_pad <= 64u) ? 48u : (slots >= 2u ? 96u : 192u);
        nb = ceil_div(shape_n, bn);
    } else {
        bn = (slots >= 8u && m_pad <= 64u) ? 48u : (slots >= 4u ? 96u : 192u);
        nb = ceil_div(shape_n, bn);
    }

    const uint32_t max_mb_1wave = slots >= nb ? (slots / nb) : 1u;
    const uint32_t tasks_per_m = nb << ks_shift;
    const uint32_t target_mb = (m_pad >= 192u && cores >= tasks_per_m && m_pad > (max_mb_1wave << 6))
        ? ((m_pad + 63u) >> 6)
        : max_mb_1wave;

    const uint32_t raw_bm = (ceil_div(m_pad, target_mb) + 15u) & ~15u;
    const uint32_t bm = raw_bm <= 16u ? 16u
        : (raw_bm <= 32u ? 32u
        : (raw_bm <= 48u ? 48u
        : (raw_bm <= 64u ? 64u
        : (raw_bm <= 96u ? 96u : 128u))));

    const uint32_t mb = ceil_div(m_eff, bm);
    const uint32_t num_tasks = mb * tasks_per_m;
    const bool can_pipe = (num_tasks > cores) && (mb > 1u) && (cores >= tasks_per_m);
    return {bm, bn, ks, ks_shift, can_pipe};
}

__aicore__ inline void run_mega_gate(
    __gm__ bfloat16_t* x_ptr,
    __gm__ bfloat16_t* w_ptr,
    __gm__ float* bias_ptr,
    uint32_t bias_rows,
    __gm__ float* scratch_ptr,
    uint64_t scratch_elems,
    __gm__ int32_t* out_indices,
    __gm__ float* out_weights,
    uint32_t capacity,
    uint32_t active,
    uint32_t shape_n,
    uint32_t full_k,
    uint32_t num_topk,
    bool clear_tail,
    uint32_t block_idx,
    uint32_t num_cores
) {
    constexpr uint32_t kMaxBlockM = 128;
    constexpr uint32_t kMaxBlockN = 192;
    constexpr uint32_t kMaxMadN = 128;
    constexpr uint32_t BLOCK_K = 128;
    constexpr uint32_t MAD_K = 128;
    constexpr uint32_t kNumL1Stages = 4;
    constexpr uint32_t kNumL0Stages = 2;
    constexpr uint32_t kNumL0CStages = 2;
    static_assert(kNumL1Stages * uint64_t(kMaxBlockM + kMaxBlockN) * BLOCK_K * sizeof(bfloat16_t) <= L1SizeBytes);
    static_assert(kNumL0Stages * uint64_t(kMaxBlockM) * MAD_K * sizeof(bfloat16_t) <= L0ASizeBytes);
    static_assert(kNumL0Stages * uint64_t(kMaxMadN) * MAD_K * sizeof(bfloat16_t) <= L0BSizeBytes);
    static_assert(kNumL0CStages * uint64_t(kMaxBlockM) * kMaxMadN * sizeof(float) <= L0CSizeBytes);

    const auto tiling = select_tiling(active, shape_n, full_k, num_cores, scratch_elems);
    const uint32_t block_m = tiling.block_m;
    const uint32_t block_n = tiling.block_n;
    const uint32_t num_k_splits = tiling.num_k_splits;
    const uint32_t ks_shift = tiling.ks_shift;
    const bool pipeline = active > 0 && tiling.pipeline;
    const uint32_t shape_k = full_k >> ks_shift;
    const uint32_t stride = aligned(shape_n, FRAC_MN);

    const uint32_t num_m_blocks = active > 0 ? ceil_div(active, block_m) : 0u;
    const uint32_t num_n_blocks = ceil_div(shape_n, block_n);
    const uint32_t tasks_per_m = num_n_blocks << ks_shift;
    const uint32_t num_blocks = num_m_blocks * num_n_blocks;
    const uint32_t num_tasks = num_blocks << ks_shift;
    const uint32_t num_waves = pipeline ? ceil_div(num_tasks, num_cores) : 1u;

    const auto l2_ctrl_a = (num_n_blocks <= 2u && num_m_blocks > num_n_blocks)
        ? asc_load_l2_cache_mode::NOTALLOC_KEEP
        : asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;
    const auto l2_ctrl_b = (num_m_blocks <= 2u && num_n_blocks > num_m_blocks)
        ? asc_load_l2_cache_mode::NOTALLOC_KEEP
        : asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;

    if ASCEND_IS_AIC {
        constexpr l1_ptr<bfloat16_t> l1a_pool(kMaxBlockM, BLOCK_K, 0);
        constexpr l1_ptr<bfloat16_t> l1b_pool(kMaxBlockN, BLOCK_K, l1a_pool.offset(kNumL1Stages));
        constexpr l0a_ptr<bfloat16_t> l0a(kMaxBlockM, MAD_K, 0);
        constexpr l0b_ptr<bfloat16_t> l0b(kMaxMadN, MAD_K, 0);
        constexpr l0c_ptr<float> l0c(kMaxBlockM, kMaxMadN, 0);

        const gm_ptr<bfloat16_t> gm_a(full_k, reinterpret_cast<uintptr_t>(x_ptr), shape_k);
        const gm_ptr<bfloat16_t> gm_b(full_k, reinterpret_cast<uintptr_t>(w_ptr), shape_k);
        const gm_ptr<float> gm_d(uint64_t(stride) << ks_shift, reinterpret_cast<uintptr_t>(scratch_ptr), stride);

        if (active > 0) {
            notify<PIPE_MTE1, PIPE_MTE2, kNumL1Stages>(kL1Empty);
            notify<PIPE_M, PIPE_MTE1, kNumL0Stages>(kL0AEmpty);
            notify<PIPE_M, PIPE_MTE1, kNumL0Stages>(kL0BEmpty);
            notify<PIPE_FIX, PIPE_M, kNumL0CStages>(kL0CEmpty);
        }

        uint32_t l1_stage_idx = 0;
        uint32_t l0a_stage_idx = 0;
        uint32_t l0b_stage_idx = 0;

        const auto run_task = [&](uint32_t task_idx) __aicore__ {
            uint32_t m_block_idx, n_block_idx, k_split_idx;
            if (pipeline) {
                k_split_idx = task_idx & (num_k_splits - 1u);
                n_block_idx = (task_idx >> ks_shift) % num_n_blocks;
                m_block_idx = task_idx / tasks_per_m;
            } else {
                k_split_idx = task_idx / num_blocks;
                const uint32_t mn_idx = task_idx % num_blocks;
                m_block_idx = mn_idx / num_n_blocks;
                n_block_idx = mn_idx % num_n_blocks;
            }
            const uint32_t m_idx = m_block_idx * block_m;
            const uint32_t n_idx = n_block_idx * block_n;
            const uint32_t actual_m = min_val(active - m_idx, block_m);
            const uint32_t actual_n = min_val(shape_n - n_idx, block_n);
            const uint32_t aligned_m = aligned(actual_m, FRAC_MN);
            const uint32_t aligned_n = aligned(actual_n, FRAC_MN);
            const uint32_t mad_n_step = actual_n <= kMaxMadN ? kMaxMadN : 96u;
            const uint32_t num_n_subs = actual_n <= kMaxMadN ? 1u : 2u;
            const auto a = gm_a.batch(k_split_idx).index(m_idx, 0);
            const auto b = gm_b.batch(k_split_idx).index(n_idx, 0);
            const auto d = gm_d.batch(k_split_idx).index(m_idx, n_idx);

            for (uint32_t n_sub = 0; n_sub < num_n_subs; ++n_sub)
                wait<PIPE_FIX, PIPE_M>(kL0CEmpty, n_sub);

            for (uint32_t k_idx = 0; k_idx < shape_k;
                 k_idx += BLOCK_K, l1_stage_idx = (l1_stage_idx + 1) % kNumL1Stages) {
                const uint32_t actual_k = min_val(shape_k - k_idx, BLOCK_K);
                const bool is_last_k = k_idx + BLOCK_K >= shape_k;
                const l1_ptr<bfloat16_t> l1a_tile(aligned_m, BLOCK_K, l1a_pool[l1_stage_idx].addr);
                const l1_ptr<bfloat16_t> l1b_tile(aligned_n, BLOCK_K, l1b_pool[l1_stage_idx].addr);
                wait<PIPE_MTE1, PIPE_MTE2>(kL1Empty, l1_stage_idx);
                copy_gm_to_l1(l1a_tile, a.index(0, k_idx), actual_m, actual_k, l2_ctrl_a);
                copy_gm_to_l1(l1b_tile, b.index(0, k_idx), actual_n, actual_k, l2_ctrl_b);
                notify<PIPE_MTE2, PIPE_MTE1>(kL1Full, l1_stage_idx);
                wait<PIPE_MTE2, PIPE_MTE1>(kL1Full, l1_stage_idx);

                const auto l0a_tile = l0a[l0a_stage_idx].as_mad_aligned(actual_m, actual_k);
                wait<PIPE_M, PIPE_MTE1>(kL0AEmpty, l0a_stage_idx);
                copy_l1_to_l0a(l0a_tile, l1a_tile, 0, 0);
                notify<PIPE_MTE1, PIPE_M>(kL0AFull, l0a_stage_idx);
                wait<PIPE_MTE1, PIPE_M>(kL0AFull, l0a_stage_idx);

                const auto unit_flag = is_last_k
                    ? asc_unit_flag_mode::ENABLE_UPDATE
                    : asc_unit_flag_mode::ENABLE_KEEP;

                for (uint32_t n_mad_idx = 0, n_sub = 0; n_mad_idx < actual_n;
                     n_mad_idx += mad_n_step, ++n_sub) {
                    const uint32_t sub_n = min_val(actual_n - n_mad_idx, mad_n_step);
                    const auto l0b_tile = l0b[l0b_stage_idx].as_mad_aligned(sub_n, actual_k);
                    const auto l0c_tile = l0c[n_sub].as_mad_aligned(actual_m, sub_n);
                    wait<PIPE_M, PIPE_MTE1>(kL0BEmpty, l0b_stage_idx);
                    copy_l1_to_l0b(l0b_tile, l1b_tile, n_mad_idx, 0);
                    notify<PIPE_MTE1, PIPE_M>(kL0BFull, l0b_stage_idx);
                    wait<PIPE_MTE1, PIPE_M>(kL0BFull, l0b_stage_idx);
                    asc_mmad(l0c_tile.ptr(), l0a_tile.ptr(), l0b_tile.ptr(),
                             actual_m, actual_k, sub_n, unit_flag, true, false,
                             k_idx == 0);
                    notify<PIPE_M, PIPE_MTE1>(kL0BEmpty, l0b_stage_idx);
                    l0b_stage_idx = (l0b_stage_idx + 1) % kNumL0Stages;

                    if (is_last_k) {
                        copy_l0c_to_gm(d.index(0, n_mad_idx).ptr(), l0c_tile, actual_m, sub_n, d.stride_outer);
                        notify<PIPE_FIX, PIPE_M>(kL0CEmpty, n_sub);
                    }
                }
                notify<PIPE_M, PIPE_MTE1>(kL0AEmpty, l0a_stage_idx);
                l0a_stage_idx = (l0a_stage_idx + 1) % kNumL0Stages;
                notify<PIPE_MTE1, PIPE_MTE2>(kL1Empty, l1_stage_idx);
            }
        };

        if (pipeline) {
            for (uint32_t wave_idx = 0; wave_idx < num_waves; ++wave_idx) {
                const uint8_t flag = static_cast<uint8_t>(wave_idx & 1u);
                if (wave_idx >= 2u) {
                    wait_intra_block(PIPE_FIX, 0, 2u + flag);
                    wait_intra_block(PIPE_FIX, 1, 2u + flag);
                }
                const uint32_t task_idx = wave_idx * num_cores + block_idx;
                if (task_idx < num_tasks)
                    run_task(task_idx);
                asc_sync_inter_arrive(PIPE_FIX, flag);
                asc_sync_inter_wait(PIPE_FIX, flag);
                set_intra_block(PIPE_FIX, 0, flag);
                set_intra_block(PIPE_FIX, 1, flag);
            }
        } else {
            if (active > 0) {
                for (uint32_t task_idx = block_idx; task_idx < num_tasks; task_idx += num_cores)
                    run_task(task_idx);
            }
            asc_sync_inter_arrive(PIPE_FIX, 0);
            asc_sync_inter_wait(PIPE_FIX, 0);
            set_intra_block(PIPE_FIX, 0, 0);
            set_intra_block(PIPE_FIX, 1, 0);
        }

        if (active > 0) {
            wait<PIPE_FIX, PIPE_M, kNumL0CStages>(kL0CEmpty);
            wait<PIPE_MTE1, PIPE_MTE2, kNumL1Stages>(kL1Empty);
            wait<PIPE_M, PIPE_MTE1, kNumL0Stages>(kL0AEmpty);
            wait<PIPE_M, PIPE_MTE1, kNumL0Stages>(kL0BEmpty);
        }
    } else {
#if defined(__DAV_VEC__)
        constexpr uint32_t kMaxBatchRows = 8;
        constexpr uint32_t kMaxSplits = 8;
        constexpr uint32_t kMaxStride = 384;
        constexpr uint32_t kOutStride = 16;

        constexpr uint64_t kScoresOffset = 0;
        constexpr uint64_t kScoresBytes = uint64_t(kMaxBatchRows) * kMaxSplits * kMaxStride * sizeof(float);
        constexpr uint64_t kBiasOffset = aligned(kScoresOffset + kScoresBytes, 256u);
        constexpr uint64_t kBiasBytes = uint64_t(kMaxBatchRows) * kMaxStride * sizeof(float);
        constexpr uint64_t kOutIdxOffset = aligned(kBiasOffset + kBiasBytes, 256u);
        constexpr uint64_t kOutIdxBytes = uint64_t(kMaxBatchRows) * kOutStride * sizeof(int32_t);
        constexpr uint64_t kOutWOffset = aligned(kOutIdxOffset + kOutIdxBytes, 256u);
        constexpr uint64_t kTotalUBBytes = kOutWOffset + uint64_t(kMaxBatchRows) * kOutStride * sizeof(float);
        static_assert(kTotalUBBytes + 16 * 1024 <= UBSizeBytes);

        const uint32_t aiv_id = asc_get_sub_block_id();
        const uint32_t aiv_idx = block_idx * 2 + aiv_id;
        const uint32_t total_aivs = num_cores * 2;

        const gm_ptr<float> gm_bias(shape_n, reinterpret_cast<uintptr_t>(bias_ptr));
        const gm_ptr<float> gm_d(stride, reinterpret_cast<uintptr_t>(scratch_ptr));
        const ub_ptr<float> ub_scores(kMaxBatchRows * num_k_splits, stride, kScoresOffset);
        const ub_ptr<float> ub_bias(kMaxBatchRows, stride, kBiasOffset);
        constexpr ub_ptr<int32_t> ub_out_idx(kMaxBatchRows, kOutStride, kOutIdxOffset);
        constexpr ub_ptr<float> ub_out_w(kMaxBatchRows, kOutStride, kOutWOffset);

        const bool bias_is_2d = bias_rows > 1;
        bool broadcast_bias_loaded = false;

        // Overlap inactive tail zeroing behind Wave 0 AIC GEMM execution.
        if (clear_tail && active < capacity) {
            const uint32_t first_tail = active + aiv_idx * kMaxBatchRows;
            if (first_tail < capacity) {
                vf_zero_words<kMaxBatchRows * kOutStride>(ub_out_idx.ptr());
                notify<PIPE_V, PIPE_MTE3>(kResultFull);
                wait<PIPE_V, PIPE_MTE3>(kResultFull);
                for (uint32_t tail_row = first_tail; tail_row < capacity;
                     tail_row += total_aivs * kMaxBatchRows) {
                    const uint32_t n_clear = min_val(kMaxBatchRows, capacity - tail_row);
                    copy_ub_to_gm_rows(out_indices + uint64_t(tail_row) * num_topk, ub_out_idx,
                                       n_clear, num_topk, num_topk * sizeof(int32_t));
                    copy_ub_to_gm_rows(out_weights + uint64_t(tail_row) * num_topk,
                                       ub_ptr<float>(kMaxBatchRows, kOutStride, kOutIdxOffset),
                                       n_clear, num_topk, num_topk * sizeof(float));
                }
                notify<PIPE_MTE3, PIPE_V>(kTailReady);
                wait<PIPE_MTE3, PIPE_V>(kTailReady);
            }
        }

        for (uint32_t wave_idx = 0; wave_idx < num_waves; ++wave_idx) {
            const uint8_t flag = static_cast<uint8_t>(wave_idx & 1u);
            const uint32_t begin_tok = (!pipeline || wave_idx == 0)
                ? 0u
                : min_val(active, ((wave_idx * num_cores) / tasks_per_m) * block_m);
            const uint32_t end_tok = (!pipeline || wave_idx + 1 == num_waves)
                ? active
                : min_val(active, (((wave_idx + 1) * num_cores) / tasks_per_m) * block_m);
            const uint32_t wave_tokens = end_tok > begin_tok ? (end_tok - begin_tok) : 0u;
            const uint32_t rows_per_aiv = ceil_div(wave_tokens, total_aivs);
            const uint32_t row_begin = min_val(end_tok, begin_tok + aiv_idx * rows_per_aiv);
            const uint32_t row_end = min_val(end_tok, row_begin + rows_per_aiv);

            if (row_begin < row_end && !bias_is_2d && bias_rows == 1 && !broadcast_bias_loaded) {
                copy_gm_to_ub_padded(ub_bias, gm_bias, 1, shape_n);
                broadcast_bias_loaded = true;
            }
            wait_intra_block(PIPE_MTE2, aiv_id, flag);

            for (uint32_t token_idx = row_begin; token_idx < row_end; token_idx += kMaxBatchRows) {
                const uint32_t num_rows = min_val(kMaxBatchRows, row_end - token_idx);
                uint32_t valid_bias_rows = bias_rows;
                if (bias_is_2d) {
                    valid_bias_rows = token_idx < bias_rows ? min_val(num_rows, bias_rows - token_idx) : 0;
                    if (valid_bias_rows > 0) {
                        copy_gm_to_ub_padded(ub_bias, gm_bias.index(token_idx, 0), valid_bias_rows, shape_n);
                    }
                }
                if (shape_n == stride) {
                    asc_copy_gm2ub_align(ub_scores.ptr(), gm_d.index(uint64_t(token_idx) * num_k_splits, 0).ptr(),
                                         1, num_rows * num_k_splits * stride * sizeof(float),
                                         0, 0, false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, 0, 0);
                } else {
                    copy_gm_to_ub_padded(ub_scores, gm_d.index(uint64_t(token_idx) * num_k_splits, 0),
                                         num_rows * num_k_splits, shape_n);
                }
                notify<PIPE_MTE2, PIPE_V>(kScoresFull);
                wait<PIPE_MTE2, PIPE_V>(kScoresFull);

                vf_score_and_select<kOutStride>(
                    ub_scores.ptr(), ub_bias.ptr(),
                    ub_out_idx.ptr(), ub_out_w.ptr(),
                    num_rows, shape_n, stride, num_k_splits, num_topk,
                    valid_bias_rows, static_cast<uint32_t>(bias_is_2d));

                notify<PIPE_V, PIPE_MTE3>(kResultFull);
                wait<PIPE_V, PIPE_MTE3>(kResultFull);
                copy_ub_to_gm_rows(out_indices + uint64_t(token_idx) * num_topk, ub_out_idx,
                                   num_rows, num_topk, num_topk * sizeof(int32_t));
                copy_ub_to_gm_rows(out_weights + uint64_t(token_idx) * num_topk, ub_out_w,
                                   num_rows, num_topk, num_topk * sizeof(float));
                notify<PIPE_MTE3, PIPE_MTE2>(kBatchDone);
                wait<PIPE_MTE3, PIPE_MTE2>(kBatchDone);
            }

            if (pipeline && wave_idx + 2u < num_waves) {
                set_intra_block(PIPE_V, aiv_id, 2u + flag);
            }
        }
#endif
    }
}

} // namespace deep_gemm::mega_gate_pypto

// BEGIN PyPTO adapter: descriptor binding
/*
 * Copyright (c) PyPTO Contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

namespace {

template <typename T>
__aicore__ inline __gm__ T* gate_data(__gm__ int64_t* slots, uint32_t index) {
    auto* tensor = reinterpret_cast<__gm__ Tensor*>(slots[index]);
    return reinterpret_cast<__gm__ T*>(tensor->buffer.addr) + tensor->start_offset;
}

__aicore__ inline int64_t gate_dim(__gm__ int64_t* slots, uint32_t index, uint32_t axis) {
    auto* tensor = reinterpret_cast<__gm__ Tensor*>(slots[index]);
    return tensor->shapes[axis];
}

} // namespace

// Signature:
// 0: x [x_rows, hidden] BF16
// 1: gate_w [n_experts, hidden] BF16
// 2: bias [bias_rows, n_experts] FP32
// 3: scratch [scratch_elems] FP32
// 4: indices [capacity, topk] INT32
// 5: weights [capacity, topk] FP32
// 6: num_tokens (INT32 scalar)
// 7: clear_tail (INT32 scalar)
extern "C" __aicore__ void kernel_entry(__gm__ int64_t* slots) {
    #pragma unroll
    for (uint32_t i = 0; i < 6; ++i) {
        auto* desc = reinterpret_cast<__gm__ uint8_t*>(slots[i]);
        dcci(desc, SINGLE_CACHE_LINE);
        dcci(desc + 64, SINGLE_CACHE_LINE);
    }
    const int64_t x_rows = gate_dim(slots, 0, 0);
    const uint32_t shape_n = static_cast<uint32_t>(gate_dim(slots, 1, 0));
    const uint32_t full_k = static_cast<uint32_t>(gate_dim(slots, 1, 1));
    const int64_t bias_rows_raw = gate_dim(slots, 2, 0);
    const int64_t scratch_raw = gate_dim(slots, 3, 0);
    const uint32_t capacity = static_cast<uint32_t>(gate_dim(slots, 4, 0));
    const uint32_t num_topk = static_cast<uint32_t>(gate_dim(slots, 4, 1));
    const int32_t requested = static_cast<int32_t>(slots[6]);
    const bool clear_tail = static_cast<int32_t>(slots[7]) != 0;

    uint32_t limit = capacity;
    if (x_rows >= 0 && static_cast<uint32_t>(x_rows) < limit)
        limit = static_cast<uint32_t>(x_rows);
    const uint32_t active = requested <= 0 ? 0u : (static_cast<uint32_t>(requested) > limit ? limit : static_cast<uint32_t>(requested));
    const uint32_t bias_rows = bias_rows_raw <= 0 ? 0u : static_cast<uint32_t>(bias_rows_raw);
    const uint64_t scratch_elems = scratch_raw <= 0 ? 0ull : static_cast<uint64_t>(scratch_raw);
    const uint32_t stride = deep_gemm::mega_gate_pypto::aligned(shape_n, deep_gemm::mega_gate_pypto::FRAC_MN);

    if (shape_n == 0 || shape_n > 384 || num_topk == 0 || num_topk > 16 || num_topk > shape_n ||
        full_k == 0 || full_k % 64 != 0 || (active > 0 && scratch_elems < uint64_t(active) * stride))
        trap();

    const uint64_t saved_ctrl = get_ctrl();
    asc_init();
    deep_gemm::mega_gate_pypto::run_mega_gate(
        gate_data<bfloat16_t>(slots, 0),
        gate_data<bfloat16_t>(slots, 1),
        gate_data<float>(slots, 2),
        bias_rows,
        gate_data<float>(slots, 3),
        scratch_elems,
        gate_data<int32_t>(slots, 4),
        gate_data<float>(slots, 5),
        capacity,
        active,
        shape_n,
        full_k,
        num_topk,
        clear_tail,
        get_block_idx(slots),
        get_block_num(slots));
    asc_sync_pipe(PIPE_ALL);
#if defined(__DAV_VEC__)
    constexpr uint64_t unit_loop = (uint64_t{1} << 21) | 1;
    set_loop_size_ubtoout(unit_loop);
    set_loop_size_outtoub(unit_loop);
#endif
    set_ctrl(saved_ctrl);
}
// END PyPTO adapter: descriptor binding
