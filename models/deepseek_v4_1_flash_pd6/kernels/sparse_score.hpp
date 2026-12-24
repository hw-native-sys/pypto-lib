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

#include "paged_score.hpp"

#if !defined(PREFILL_FP32_HEAD_SUM)
// DeepGEMM-Ascend: fd5d22d8 (paged_sparse_mqa_logits)
// === DeepGEMM layout/sparse_mqa_logits.hpp ===

// Row IDs always refer to private MLA pages. Only the first sparse scorer
// translates the source addresses used to produce the compact NZ buffer.
template <uint32_t Rows, bool kNative>
struct SparseInput {
    __gm__ uint32_t* native_of_target;
    uint64_t raw;
    uint64_t stride;
    static __aicore__ SparseInput bind(__gm__ int64_t* args) {
        if constexpr (kNative) {
            return {data<uint32_t>(args, 9), reinterpret_cast<uintptr_t>(data<uint8_t>(args, 8)),
                    static_cast<uint64_t>(reinterpret_cast<__gm__ Tensor*>(args[8])->strides[0])};
        }
        return {};
    }

    struct Ref {
        uint64_t key;
        uint64_t scale;
        bool native;
    };

    __aicore__ Ref resolve(uint32_t token, uint64_t k, uint64_t s, uint64_t dk, uint64_t ds) const {
        const uint32_t page = token / Rows;
        const uint32_t row = token % Rows;
        const uint32_t src = kNative ? native_of_target[page] : 0;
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
template <uint32_t kSplitKV, uint32_t kPageKV, bool kIsFP4, uint32_t kSparseBlockKV, bool kNative>
__aicore__ inline void paged_sparse_mqa_prefetch_kv_split(
    SparseInput<kPageKV, kNative> inputs, __gm__ uint8_t* raw_data, uint64_t data_page_stride,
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

template <bool kFirst, bool kIsFP4, uint32_t kNumHeads, uint32_t kSparseBlockKV, uint32_t kPageKV, bool kNative>
__aicore__ inline void paged_sparse_mqa_logits_core(
    uint32_t core_id, uint32_t subblock_id,
    uint32_t weights_stride, uint32_t logits_stride,
    __gm__ uint8_t* q, __gm__ int16_t* sf_q,
    SparseInput<kPageKV, kNative> inputs, __gm__ uint8_t* raw_data, uint64_t data_page_stride,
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

template <bool kFirst, bool kNative = false>
static __aicore__ __attribute__((noinline)) void run_reindex_score(__gm__ int64_t* args) {
    constexpr uint32_t compact_slot = kNative ? 10 : 8;
    if (args[compact_slot + 2] <= 0)
        return;
    auto key = reinterpret_cast<__gm__ Tensor*>(args[3]);
    auto scale = reinterpret_cast<__gm__ Tensor*>(args[4]);
    auto weights_t = reinterpret_cast<__gm__ Tensor*>(args[2]);
    auto logits_t = reinterpret_cast<__gm__ Tensor*>(args[compact_slot + 1]);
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
                SparseInput<64, kNative>::bind(args),
                data<uint8_t>(args, 3), data_page_stride,
                data<uint8_t>(args, 4), sf_page_stride,
                data<uint8_t>(args, compact_slot), data<bfloat16_t>(args, 2), data<bfloat16_t>(args, compact_slot + 1),
                data<uint32_t>(args, 5), reinterpret_cast<__gm__ uint16_t*>(data<int16_t>(args, 6)),
                data<uint32_t>(args, 7));
        } else {
            paged_sparse_mqa_logits_core<kFirst, true, 32, 8, 128>(
                core_id, subblock_id, weights_stride, logits_stride,
                data<uint8_t>(args, 0), reinterpret_cast<__gm__ int16_t*>(data<uint8_t>(args, 1)),
                SparseInput<128, kNative>::bind(args),
                data<uint8_t>(args, 3), data_page_stride,
                data<uint8_t>(args, 4), sf_page_stride,
                data<uint8_t>(args, compact_slot), data<bfloat16_t>(args, 2), data<bfloat16_t>(args, compact_slot + 1),
                data<uint32_t>(args, 5), reinterpret_cast<__gm__ uint16_t*>(data<int16_t>(args, 6)),
                data<uint32_t>(args, 7));
        }
    }
    asc_sync();
    set_ctrl(saved_ctrl);
}

}  // namespace deep_gemm


#endif
