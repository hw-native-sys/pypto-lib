// Copyright (c) PyPTO Contributors.
// SPDX-License-Identifier: CANN-Open-Software-License-2.0
/*
MIT License

Copyright (c) 2025 DeepSeek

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
// Fused AIV kernel for V4.1 DSpark Markov sampling:
//   mode 0: direct Radix Top-1024 + Softmax + 8-way Top-P + Philox + Pool + Next W1 Gather
//   mode 1: Split-N stage 1 (per-shard Top-1024 -> GM)
//   mode 2: Split-N stage 2 (merge shard Top-1024 in UB + Sample + Pool + Next W1 Gather)
#define DEEP_SELECT_IS_BUILD_ON_ASCEND 1

#include "tensor.h"
#include "intrinsic.h"
#include <cstdint>
#include <c_api/asc_simd.h>
#include <c_api/cache_ctrl/cache_ctrl.h>

static __aicore__ void markov_topk_dispatch(__gm__ int64_t* args);

extern "C" __aicore__ __attribute__((section(".text"))) void kernel_entry(__gm__ int64_t* args) {
    markov_topk_dispatch(args);
}

// Inline the scan in the fused Markov kernel. Standalone sampling keeps a separate call.
#define PD6_FUSED_MARKOV_TOPK
#include "sampling_topk.hpp"
#undef PD6_FUSED_MARKOV_TOPK

namespace topk_select_ascend_fp32 {

template <const Config& CONFIG>
__aicore__ __attribute__((always_inline)) inline void Kernel<CONFIG>::run_to_ub(const RowArgs& row) {
    run<false>(row);

    __ubuf__ Ub* ub_ptr = reinterpret_cast<__ubuf__ Ub*>(0);
    __ubuf__ Ub& ub = *ub_ptr;
    event_t nan_lane_count_ready = event_t(Flags::NAN_LANE_COUNT_READY);
    wait_flag(PIPE_V, PIPE_S, nan_lane_count_ready);
    if (ub.state.nan_lane_count != 0 && row.abort_when_nan_found) {
        trap();
    }
}

template <const Config& CONFIG>
__aicore__ __attribute__((always_inline)) inline void Kernel<CONFIG>::merge_from_gm_to_ub(
    __gm__ float* shard_vals, __gm__ uint32_t* shard_ids,
    uint32_t total_cand, bool abort_when_nan_found) {
    __ubuf__ Ub* ub_ptr = reinterpret_cast<__ubuf__ Ub*>(0);
    __ubuf__ Ub& ub = *ub_ptr;
    // Load all shard candidates (2048/4096/8192 <= 13312) directly into UB in 2048-elem chunks.
    for (uint32_t off = 0; off < total_cand; off += SHUFFLE_PAGE_SIZE) {
        const uint32_t chunk = (total_cand - off < SHUFFLE_PAGE_SIZE) ? (total_cand - off) : SHUFFLE_PAGE_SIZE;
        pto_load_dynamic<float, SHUFFLE_PAGE_SIZE>(ub.candidate_value + off, shard_vals + off, chunk);
        pto_load_dynamic<uint32_t, SHUFFLE_PAGE_SIZE>(ub.candidate_index + off, shard_ids + off, chunk);
    }
    event_t loaded = event_t(0);
    set_flag(PIPE_MTE2, PIPE_V, loaded);
    wait_flag(PIPE_MTE2, PIPE_V, loaded);
    build_high_histogram_vf<true>(ub, ub.candidate_value, total_cand, MAX_TOPK);
    select_candidates_vf<true>(ub, MAX_TOPK, total_cand, 0, 0, 0);
    event_t nan_ready = event_t(Flags::NAN_LANE_COUNT_READY);
    set_flag(PIPE_V, PIPE_S, nan_ready);
    wait_flag(PIPE_V, PIPE_S, nan_ready);
    if (ub.state.nan_lane_count != 0 && abort_when_nan_found) {
        trap();
    }
}

__simd_callee__ inline void make_shift_lane(
    vector_int32_t lane, vector_int32_t i_zero, vector_bool full,
    int32_t dist, vector_uint32_t& out_idx, vector_bool& out_act) {
    vector_int32_t prev;
    asc_add_scalar(prev, lane, -dist, full);
    asc_max(prev, prev, i_zero, full);
    out_idx = reinterpret_cast<vector_uint32_t&>(prev);
    asc_ge_scalar(out_act, lane, dist, full);
}

// Single-VF fused Softmax + 0-round/8-way Top-P + asc_unsqueeze filter + quantized CDF.
static __simd_vf__ void sample_cdf_1024_vf(
    __ubuf__ float* x, __ubuf__ float* probs, __ubuf__ float* logs,
    __ubuf__ uint32_t* cdf, __ubuf__ uint32_t* scratch_u32,
    uint32_t inv_temp_bits, uint32_t target_bits) {
    constexpr uint32_t TOPK = 1024;
    constexpr uint32_t LANES = 64;
    constexpr uint32_t VEC_COUNT = TOPK / LANES;
    constexpr uint32_t MAX_PROB_BITS = 0x3F8020C5u;  // 1.001f
    constexpr uint32_t MIN_PROB_BITS = 0x2F800000u;  // 2^-32
    constexpr float MIN_PROB = 2.3283064365386963e-10f;
    constexpr float CDF_SCALE = 2147483648.0f;
    vector_bool full = asc_create_mask_b32(PAT_ALL);
    vector_float running_max, zero, minus_inf, p_min, scale_v;
    asc_duplicate_scalar(running_max, -__builtin_inff(), full);
    asc_duplicate_scalar(zero, 0.0f, full);
    asc_duplicate_scalar(minus_inf, -__builtin_inff(), full);
    asc_duplicate_scalar(p_min, MIN_PROB, full);
    asc_duplicate_scalar(scale_v, CDF_SCALE, full);

    vector_uint32_t inv_u;
    asc_duplicate_scalar(inv_u, inv_temp_bits, full);
    vector_float inv_v = reinterpret_cast<vector_float&>(inv_u);

    // 1. Max logit across 1024 candidates.
    auto* x_ptr = x;
    #pragma unroll 1
    for (uint32_t g = 0; g < VEC_COUNT; ++g) {
        vector_float v;
        asc_loadalign_postupdate(v, x_ptr, static_cast<int32_t>(LANES));
        asc_max(running_max, running_max, v, full);
    }
    vector_float max_logit;
    asc_reduce_max(max_logit, running_max, full);
    asc_duplicate(max_logit, max_logit, full);

    // 2. LogSumExp normalizer.
    vector_float running_sum = zero;
    x_ptr = x;
    #pragma unroll 1
    for (uint32_t g = 0; g < VEC_COUNT; ++g) {
        vector_float v, diff, scaled, ev;
        asc_loadalign_postupdate(v, x_ptr, static_cast<int32_t>(LANES));
        asc_sub(diff, v, max_logit, full);
        asc_mul(scaled, diff, inv_v, full);
        asc_exp(ev, scaled, full);
        asc_add(running_sum, running_sum, ev, full);
    }
    vector_float lse, ln_lse, norm_offset;
    asc_reduce_sum(lse, running_sum, full);
    asc_duplicate(lse, lse, full);
    asc_ln(ln_lse, lse, full);
    asc_neg(norm_offset, ln_lse, full);

    // 3. Normalized log-probs (cached in UB), cleaned probs, and exact bitwise max_p.
    vector_float running_max_p = zero;
    x_ptr = x;
    auto* probs_ptr = probs;
    auto* logs_ptr = logs;
    #pragma unroll 1
    for (uint32_t g = 0; g < VEC_COUNT; ++g) {
        vector_float v, diff, normalized, p, clean_p;
        asc_loadalign_postupdate(v, x_ptr, static_cast<int32_t>(LANES));
        asc_sub(diff, v, max_logit, full);
        normalized = norm_offset;
        asc_mula(normalized, diff, inv_v, full);
        asc_storealign_postupdate(logs_ptr, normalized, static_cast<int32_t>(LANES), full);
        asc_exp(p, normalized, full);
        vector_bool eligible;
        asc_ge(eligible, p, p_min, full);
        asc_select(clean_p, p, zero, eligible);
        asc_max(running_max_p, running_max_p, clean_p, full);
        asc_storealign_postupdate(probs_ptr, clean_p, static_cast<int32_t>(LANES), full);
    }
    asc_mem_bar(VST_VLD);

    // Precompute shifted gather indices for 6-stage in-register prefix sum (1,2,4,8,16,32).
    vector_int32_t lane, i_zero, i_one;
    asc_arange(lane, int32_t(0));
    asc_duplicate_scalar(i_zero, int32_t(0), full);
    asc_duplicate_scalar(i_one, int32_t(1), full);
    vector_uint32_t idx1, idx2, idx4, idx8, idx16, idx32;
    vector_bool act1, act2, act4, act8, act16, act32;
    make_shift_lane(lane, i_zero, full, 1, idx1, act1);
    make_shift_lane(lane, i_zero, full, 2, idx2, act2);
    make_shift_lane(lane, i_zero, full, 4, idx4, act4);
    make_shift_lane(lane, i_zero, full, 8, idx8, act8);
    make_shift_lane(lane, i_zero, full, 16, idx16, act16);
    make_shift_lane(lane, i_zero, full, 32, idx32, act32);

    constexpr uint32_t ONE_F32_BITS = 0x3F800000u;
    if (target_bits >= ONE_F32_BITS) {
        // Fast path: top_p >= 1.0 skips search, filter, and extra exp() pass completely.
        vector_int32_t carry = i_zero;
        auto* p_in = probs;
        auto* cdf_out = cdf;
        #pragma unroll 1
        for (uint32_t g = 0; g < VEC_COUNT; ++g) {
            vector_float p, scaled;
            asc_loadalign_postupdate(p, p_in, static_cast<int32_t>(LANES));
            asc_mul(scaled, p, scale_v, full);
            vector_int32_t prefix;
            asc_cast(prefix, scaled, full,
                     std::integral_constant<asc_cast_round_mode, asc_cast_round_mode::RZ>{},
                     std::integral_constant<asc_cast_saturation_mode, asc_cast_saturation_mode::SAT>{});
            vector_int32_t shifted, masked;
            asc_gather(shifted, prefix, idx1);  asc_select(masked, shifted, i_zero, act1);  asc_add(prefix, prefix, masked, full);
            asc_gather(shifted, prefix, idx2);  asc_select(masked, shifted, i_zero, act2);  asc_add(prefix, prefix, masked, full);
            asc_gather(shifted, prefix, idx4);  asc_select(masked, shifted, i_zero, act4);  asc_add(prefix, prefix, masked, full);
            asc_gather(shifted, prefix, idx8);  asc_select(masked, shifted, i_zero, act8);  asc_add(prefix, prefix, masked, full);
            asc_gather(shifted, prefix, idx16); asc_select(masked, shifted, i_zero, act16); asc_add(prefix, prefix, masked, full);
            asc_gather(shifted, prefix, idx32); asc_select(masked, shifted, i_zero, act32); asc_add(prefix, prefix, masked, full);
            vector_int32_t cumulative;
            asc_add(cumulative, prefix, carry, full);
            asc_storealign_postupdate(cdf_out, reinterpret_cast<vector_uint32_t&>(cumulative),
                                      static_cast<int32_t>(LANES), full);
            asc_duplicate_highest(carry, cumulative, full);
        }
        return;
    }

    // 4. Exact Top-P threshold search (0-round greedy/sharp shortcut, else <=10-round 8-way search).
    vector_float max_p_v;
    asc_reduce_max(max_p_v, running_max_p, full);
    asc_storealign_1st(scratch_u32 + 7 * LANES, reinterpret_cast<vector_uint32_t&>(max_p_v));
    asc_mem_bar(VST_LD);
    const uint32_t max_p_bits = scratch_u32[7 * LANES];

    uint32_t low_bits = MIN_PROB_BITS;
    uint32_t above_mass_bits = 0u;  // +0.0f
    if (max_p_bits >= target_bits) {
        low_bits = max_p_bits;
        above_mass_bits = 0u;
    } else {
        uint32_t high_bits = (max_p_bits + 1u < MAX_PROB_BITS) ? (max_p_bits + 1u) : MAX_PROB_BITS;
        if (high_bits <= low_bits) high_bits = low_bits + 1u;
        #pragma unroll 1
        for (uint32_t round = 0; round < 10; ++round) {
            const uint32_t width = high_bits - low_bits;
            if (width <= 1u) break;
            uint32_t q[7];
            if (width <= 8u) {
                for (uint32_t k = 0; k < 7; ++k) {
                    q[k] = (low_bits + k + 1u < high_bits) ? (low_bits + k + 1u) : high_bits;
                }
            } else {
                for (uint32_t k = 0; k < 7; ++k) {
                    q[k] = low_bits + ((width * (k + 1u)) >> 3);
                }
            }
            vector_uint32_t u0, u1, u2, u3, u4, u5, u6;
            asc_duplicate_scalar(u0, q[0], full);
            asc_duplicate_scalar(u1, q[1], full);
            asc_duplicate_scalar(u2, q[2], full);
            asc_duplicate_scalar(u3, q[3], full);
            asc_duplicate_scalar(u4, q[4], full);
            asc_duplicate_scalar(u5, q[5], full);
            asc_duplicate_scalar(u6, q[6], full);
            vector_float q0 = reinterpret_cast<vector_float&>(u0);
            vector_float q1 = reinterpret_cast<vector_float&>(u1);
            vector_float q2 = reinterpret_cast<vector_float&>(u2);
            vector_float q3 = reinterpret_cast<vector_float&>(u3);
            vector_float q4 = reinterpret_cast<vector_float&>(u4);
            vector_float q5 = reinterpret_cast<vector_float&>(u5);
            vector_float q6 = reinterpret_cast<vector_float&>(u6);

            vector_float s0 = zero, s1 = zero, s2 = zero, s3 = zero, s4 = zero, s5 = zero, s6 = zero;
            auto* p_scan = probs;
            #pragma unroll 1
            for (uint32_t g = 0; g < VEC_COUNT; ++g) {
                vector_float p, sel;
                vector_bool k0, k1, k2, k3, k4, k5, k6;
                asc_loadalign_postupdate(p, p_scan, static_cast<int32_t>(LANES));
                asc_ge(k0, p, q0, full); asc_select(sel, p, zero, k0); asc_add(s0, s0, sel, full);
                asc_ge(k1, p, q1, full); asc_select(sel, p, zero, k1); asc_add(s1, s1, sel, full);
                asc_ge(k2, p, q2, full); asc_select(sel, p, zero, k2); asc_add(s2, s2, sel, full);
                asc_ge(k3, p, q3, full); asc_select(sel, p, zero, k3); asc_add(s3, s3, sel, full);
                asc_ge(k4, p, q4, full); asc_select(sel, p, zero, k4); asc_add(s4, s4, sel, full);
                asc_ge(k5, p, q5, full); asc_select(sel, p, zero, k5); asc_add(s5, s5, sel, full);
                asc_ge(k6, p, q6, full); asc_select(sel, p, zero, k6); asc_add(s6, s6, sel, full);
            }
            vector_float r0, r1, r2, r3, r4, r5, r6;
            asc_reduce_sum(r0, s0, full); asc_storealign_1st(scratch_u32 + 0 * LANES, reinterpret_cast<vector_uint32_t&>(r0));
            asc_reduce_sum(r1, s1, full); asc_storealign_1st(scratch_u32 + 1 * LANES, reinterpret_cast<vector_uint32_t&>(r1));
            asc_reduce_sum(r2, s2, full); asc_storealign_1st(scratch_u32 + 2 * LANES, reinterpret_cast<vector_uint32_t&>(r2));
            asc_reduce_sum(r3, s3, full); asc_storealign_1st(scratch_u32 + 3 * LANES, reinterpret_cast<vector_uint32_t&>(r3));
            asc_reduce_sum(r4, s4, full); asc_storealign_1st(scratch_u32 + 4 * LANES, reinterpret_cast<vector_uint32_t&>(r4));
            asc_reduce_sum(r5, s5, full); asc_storealign_1st(scratch_u32 + 5 * LANES, reinterpret_cast<vector_uint32_t&>(r5));
            asc_reduce_sum(r6, s6, full); asc_storealign_1st(scratch_u32 + 6 * LANES, reinterpret_cast<vector_uint32_t&>(r6));
            asc_mem_bar(VST_LD);

            const uint32_t m0 = scratch_u32[0 * LANES];
            const uint32_t m1 = scratch_u32[1 * LANES];
            const uint32_t m2 = scratch_u32[2 * LANES];
            const uint32_t m3 = scratch_u32[3 * LANES];
            const uint32_t m4 = scratch_u32[4 * LANES];
            const uint32_t m5 = scratch_u32[5 * LANES];
            const uint32_t m6 = scratch_u32[6 * LANES];
            if (m6 >= target_bits) {
                low_bits = q[6];
            } else if (m5 >= target_bits) {
                low_bits = q[5]; high_bits = q[6]; above_mass_bits = m6;
            } else if (m4 >= target_bits) {
                low_bits = q[4]; high_bits = q[5]; above_mass_bits = m5;
            } else if (m3 >= target_bits) {
                low_bits = q[3]; high_bits = q[4]; above_mass_bits = m4;
            } else if (m2 >= target_bits) {
                low_bits = q[2]; high_bits = q[3]; above_mass_bits = m3;
            } else if (m1 >= target_bits) {
                low_bits = q[1]; high_bits = q[2]; above_mass_bits = m2;
            } else if (m0 >= target_bits) {
                low_bits = q[0]; high_bits = q[1]; above_mass_bits = m1;
            } else {
                high_bits = q[0]; above_mass_bits = m0;
            }
        }
    }

    // 5. Apply exact threshold + tie quota via 1-instruction asc_unsqueeze.
    vector_float cap_v;
    asc_duplicate_scalar(cap_v, static_cast<float>(TOPK), full);
    vector_uint32_t target_u, above_u, b_bits;
    asc_duplicate_scalar(target_u, target_bits, full);
    asc_duplicate_scalar(above_u, above_mass_bits, full);
    asc_duplicate_scalar(b_bits, low_bits, full);
    vector_float target_v = reinterpret_cast<vector_float&>(target_u);
    vector_float above_v = reinterpret_cast<vector_float&>(above_u);
    vector_float boundary = reinterpret_cast<vector_float&>(b_bits);

    vector_float need_mass, need_float;
    asc_sub(need_mass, target_v, above_v, full);
    asc_div(need_float, need_mass, boundary, full);
    asc_max(need_float, need_float, zero, full);
    asc_min(need_float, need_float, cap_v, full);
    vector_int32_t quota;
    asc_cast(quota, need_float, full,
             std::integral_constant<asc_cast_round_mode, asc_cast_round_mode::RU>{},
             std::integral_constant<asc_cast_saturation_mode, asc_cast_saturation_mode::SAT>{});

    vector_uint32_t equal_carry;
    asc_duplicate_scalar(equal_carry, uint32_t(0), full);
    vector_float kept_sums = zero;
    auto* p_filt = probs;
    auto* keep_ptr = cdf;
    #pragma unroll 1
    for (uint32_t g = 0; g < VEC_COUNT; ++g) {
        vector_float p, kp;
        asc_loadalign_postupdate(p, p_filt, static_cast<int32_t>(LANES));
        vector_bool equal, strict;
        asc_eq(equal, p, boundary, full);
        asc_gt(strict, p, boundary, full);
        vector_uint32_t eq_prefix, eq_inc;
        asc_unsqueeze(eq_prefix, equal);
        asc_add_scalar(eq_inc, eq_prefix, uint32_t(1), full);
        asc_select(eq_prefix, eq_inc, eq_prefix, equal);
        asc_add(eq_prefix, eq_prefix, equal_carry, full);
        vector_bool tie, keep;
        asc_le(tie, reinterpret_cast<vector_int32_t&>(eq_prefix), quota, equal);
        asc_or(keep, strict, tie, full);
        asc_select(kp, p, zero, keep);
        asc_add(kept_sums, kept_sums, kp, full);
        vector_int32_t code;
        asc_select(code, i_one, i_zero, keep);
        asc_storealign_postupdate(keep_ptr, reinterpret_cast<vector_uint32_t&>(code),
                                  static_cast<int32_t>(LANES), full);
        asc_duplicate_highest(equal_carry, eq_prefix, full);
    }

    vector_float kept_mass, log_mass;
    asc_reduce_sum(kept_mass, kept_sums, full);
    asc_duplicate(kept_mass, kept_mass, full);
    asc_ln(log_mass, kept_mass, full);
    asc_mem_bar(VST_VLD);

    // 6. Renormalize log-probs in place and compute quantized prefix-summed CDF.
    vector_int32_t carry = i_zero;
    auto* logs_in = logs;
    auto* logs_out = logs;
    auto* cdf_in = cdf;
    auto* cdf_out = cdf;
    #pragma unroll 1
    for (uint32_t g = 0; g < VEC_COUNT; ++g) {
        vector_float normalized, adj, log_v, p, scaled;
        vector_uint32_t code_u;
        asc_loadalign_postupdate(normalized, logs_in, static_cast<int32_t>(LANES));
        asc_loadalign_postupdate(code_u, cdf_in, static_cast<int32_t>(LANES));
        vector_bool keep;
        asc_eq(keep, reinterpret_cast<vector_int32_t&>(code_u), i_one, full);
        asc_sub(adj, normalized, log_mass, full);
        asc_select(log_v, adj, minus_inf, keep);
        asc_storealign_postupdate(logs_out, log_v, static_cast<int32_t>(LANES), full);
        asc_exp(p, log_v, full);
        asc_mul(scaled, p, scale_v, full);
        vector_int32_t prefix;
        asc_cast(prefix, scaled, full,
                 std::integral_constant<asc_cast_round_mode, asc_cast_round_mode::RZ>{},
                 std::integral_constant<asc_cast_saturation_mode, asc_cast_saturation_mode::SAT>{});
        vector_int32_t shifted, masked;
        asc_gather(shifted, prefix, idx1);  asc_select(masked, shifted, i_zero, act1);  asc_add(prefix, prefix, masked, full);
        asc_gather(shifted, prefix, idx2);  asc_select(masked, shifted, i_zero, act2);  asc_add(prefix, prefix, masked, full);
        asc_gather(shifted, prefix, idx4);  asc_select(masked, shifted, i_zero, act4);  asc_add(prefix, prefix, masked, full);
        asc_gather(shifted, prefix, idx8);  asc_select(masked, shifted, i_zero, act8);  asc_add(prefix, prefix, masked, full);
        asc_gather(shifted, prefix, idx16); asc_select(masked, shifted, i_zero, act16); asc_add(prefix, prefix, masked, full);
        asc_gather(shifted, prefix, idx32); asc_select(masked, shifted, i_zero, act32); asc_add(prefix, prefix, masked, full);
        vector_int32_t cumulative;
        asc_add(cumulative, prefix, carry, full);
        asc_storealign_postupdate(cdf_out, reinterpret_cast<vector_uint32_t&>(cumulative),
                                  static_cast<int32_t>(LANES), full);
        asc_duplicate_highest(carry, cumulative, full);
    }
}

static __simd_vf__ void zero_emb_256_vf(__ubuf__ uint16_t* emb_ub) {
    vector_bool full16 = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t z;
    asc_duplicate_scalar(z, uint16_t(0), full16);
    asc_storealign(emb_ub, z, full16);
    asc_storealign(emb_ub + 128, z, full16);
}

}  // namespace topk_select_ascend_fp32

namespace markov_fused {

using KernelT = topk_select_ascend_fp32::Kernel<topk_select_ascend_fp32::SAMPLING_CONFIG>;
using Ub = KernelT::Ub;

inline constexpr uint32_t TOPK = 1024;
inline constexpr uint32_t LANES = 64;
inline constexpr uint32_t VOCAB = 129280;
inline constexpr uint32_t MARKOV_RANK = 256;
inline constexpr uint32_t POOL_SLOTS = 65;
inline constexpr uint64_t SEED_OFFSET = 1000000007ULL;
inline constexpr int64_t POSITION_STEP = 10000019LL;

template <typename T>
__aicore__ inline __gm__ T* sampling_data(__gm__ int64_t* args, uint32_t index) {
    auto* tensor = reinterpret_cast<__gm__ Tensor*>(args[index]);
    return reinterpret_cast<__gm__ T*>(tensor->buffer.addr) + tensor->start_offset;
}

template <typename T>
__aicore__ inline T read_gm_coherent(__gm__ T* ptr) {
    dcci(reinterpret_cast<__gm__ uint8_t*>(ptr), SINGLE_CACHE_LINE);
    return *ptr;
}

template <typename T>
__aicore__ inline void write_gm_bypass(__gm__ T* addr, T value) {
    static_assert(sizeof(T) == 4);
    uint32_t bits = __builtin_bit_cast(uint32_t, value);
    asc_store_dev(reinterpret_cast<__gm__ uint32_t*>(addr), bits);
}

__aicore__ inline uint32_t philox_target(uint64_t seed, uint64_t sequence, uint32_t total) {
    const uint32_t cutoff = (0xFFFFFFFFu / total) * total;
    const uint32_t seq_low = static_cast<uint32_t>(sequence);
    const uint32_t seq_high = static_cast<uint32_t>(sequence >> 32);
    const uint32_t key_low = static_cast<uint32_t>(seed);
    const uint32_t key_high = static_cast<uint32_t>(seed >> 32);
    constexpr uint64_t factor0 = 0xD2511F53ULL;
    constexpr uint64_t factor1 = 0xCD9E8D57ULL;
    constexpr uint32_t bump0 = 0x9E3779B9u;
    constexpr uint32_t bump1 = 0xBB67AE85u;
    uint64_t block = 0;
    uint32_t draw = cutoff;
    while (draw >= cutoff) {
        uint32_t c0 = static_cast<uint32_t>(block);
        uint32_t c1 = static_cast<uint32_t>(block >> 32);
        uint32_t c2 = seq_low;
        uint32_t c3 = seq_high;
        uint32_t k0 = key_low;
        uint32_t k1 = key_high;
        #pragma unroll 1
        for (uint32_t round = 0; round < 10; ++round) {
            uint64_t a = factor0 * static_cast<uint64_t>(c0);
            uint64_t b = factor1 * static_cast<uint64_t>(c2);
            uint32_t next0 = static_cast<uint32_t>(b >> 32) ^ c1 ^ k0;
            uint32_t next2 = static_cast<uint32_t>(a >> 32) ^ c3 ^ k1;
            c1 = static_cast<uint32_t>(b);
            c3 = static_cast<uint32_t>(a);
            c0 = next0;
            c2 = next2;
            k0 += bump0;
            k1 += bump1;
        }
        if (c0 < cutoff) draw = c0;
        else if (c1 < cutoff) draw = c1;
        else if (c2 < cutoff) draw = c2;
        else draw = c3;
        block += 1ULL;
    }
    return draw % total;
}

// Complete in-UB sampling + direct pool publication + next-step W1 embedding gather.
// Precondition: ub.candidate_value[0..1023] and ub.candidate_index[0..1023] hold Top-1024 in UB.
__aicore__ inline void sample_publish_gather_ub(
    __gm__ float* temperatures,
    __gm__ float* top_ps,
    __gm__ int32_t* offsets,
    __gm__ int32_t* positions,
    __gm__ int64_t* seeds,
    __gm__ int32_t* slots,
    __gm__ uint16_t* w1,
    __gm__ int32_t* tokens,
    __gm__ int32_t* token_pool,
    __gm__ int32_t* index_pool,
    __gm__ float* prob_pool,
    __gm__ uint16_t* next_emb,
    uint32_t row,
    uint32_t step,
    uint32_t query_width) {
    __ubuf__ Ub* ub_ptr = reinterpret_cast<__ubuf__ Ub*>(0);
    __ubuf__ Ub& ub = *ub_ptr;

    const int32_t slot = read_gm_coherent(slots + row);
    const bool write_pool = (slot > 0 && slot < static_cast<int32_t>(POOL_SLOTS));
    const float temperature = read_gm_coherent(temperatures + row);
    const float target = read_gm_coherent(top_ps + row);
    const float inv_temp = 1.0f / temperature;

    // Overlap MTE3 index_pool store with single-VF softmax + top-p + CDF computation.
    if (write_pool) {
        event_t idx_ready = event_t(0);
        set_flag(PIPE_V, PIPE_MTE3, idx_ready);
        wait_flag(PIPE_V, PIPE_MTE3, idx_ready);
        topk_select_ascend_fp32::pto_store_dynamic_notalloc<int32_t, TOPK>(
            index_pool + (static_cast<uint32_t>(slot) * query_width + step) * TOPK,
            reinterpret_cast<__ubuf__ int32_t*>(ub.candidate_index),
            TOPK);
    }

    // UB scratch layout inside dead ub.overlay (96 KB available, all 256B-aligned).
    __ubuf__ float* probs = reinterpret_cast<__ubuf__ float*>(Ub::SORT_ARRAY0_OFFSET);
    __ubuf__ float* logs = probs + TOPK;
    __ubuf__ uint32_t* cdf = reinterpret_cast<__ubuf__ uint32_t*>(logs + TOPK);
    __ubuf__ uint32_t* scratch_u32 = cdf + TOPK;
    __ubuf__ uint16_t* emb_ub = reinterpret_cast<__ubuf__ uint16_t*>(scratch_u32 + 8 * LANES);

    const uint32_t inv_temp_bits = __builtin_bit_cast(uint32_t, inv_temp);
    const uint32_t target_bits = (target <= 0.0f) ? 0u : __builtin_bit_cast(uint32_t, target);
    topk_select_ascend_fp32::sample_cdf_1024_vf(ub.candidate_value, probs, logs, cdf, scratch_u32, inv_temp_bits, target_bits);

    // Overlap MTE3 prob_pool store with scalar Philox + CDF search + W1 gather.
    set_flag(PIPE_V, PIPE_MTE3, event_t(1));
    set_flag(PIPE_V, PIPE_S, event_t(3));
    wait_flag(PIPE_V, PIPE_MTE3, event_t(1));
    if (write_pool) {
        topk_select_ascend_fp32::pto_store_dynamic_notalloc<float, TOPK>(
            prob_pool + (static_cast<uint32_t>(slot) * query_width + step) * TOPK,
            logs,
            TOPK);
    }

    wait_flag(PIPE_V, PIPE_S, event_t(3));
    const uint32_t total = cdf[TOPK - 1];
    int32_t sampled_token;
    if (total > 0u) {
        const uint64_t seed = static_cast<uint64_t>(read_gm_coherent(seeds + row)) + SEED_OFFSET;
        const int64_t pos = static_cast<int64_t>(read_gm_coherent(positions + row));
        const int64_t offset = static_cast<int64_t>(read_gm_coherent(offsets + row));
        const uint64_t sequence = static_cast<uint64_t>(
            (pos + offset + static_cast<int64_t>(step + 1u) * POSITION_STEP) * 3LL);
        const uint32_t draw = philox_target(seed, sequence, total);
        uint32_t left = 0u;
        uint32_t right = TOPK - 1u;
        #pragma unroll 1
        for (uint32_t level = 0; level < 10; ++level) {
            uint32_t middle = (left + right) >> 1;
            if (cdf[middle] > draw) {
                right = middle;
            } else {
                left = middle + 1u;
            }
        }
        if (left >= TOPK) left = TOPK - 1u;
        sampled_token = static_cast<int32_t>(ub.candidate_index[left]);
        write_gm_bypass(tokens + row * query_width + step, sampled_token);
        if (write_pool) {
            write_gm_bypass(token_pool + static_cast<uint32_t>(slot) * query_width + step, sampled_token);
        }
    } else {
        sampled_token = read_gm_coherent(tokens + row * query_width + step);
        if (write_pool) {
            write_gm_bypass(token_pool + static_cast<uint32_t>(slot) * query_width + step, sampled_token);
        }
    }

    // Fused next-step W1 embedding gather (512B, L2-warm NormalFirstVictim for immediate W2 read).
    if (step + 1u < query_width) {
        if (sampled_token >= 0 && sampled_token < static_cast<int32_t>(VOCAB)) {
            topk_select_ascend_fp32::pto_load_dynamic<uint16_t, MARKOV_RANK>(
                emb_ub, w1 + static_cast<uint64_t>(sampled_token) * MARKOV_RANK, MARKOV_RANK);
            set_flag(PIPE_MTE2, PIPE_MTE3, event_t(2));
            wait_flag(PIPE_MTE2, PIPE_MTE3, event_t(2));
        } else {
            topk_select_ascend_fp32::zero_emb_256_vf(emb_ub);
            set_flag(PIPE_V, PIPE_MTE3, event_t(2));
            wait_flag(PIPE_V, PIPE_MTE3, event_t(2));
        }
        topk_select_ascend_fp32::pto_store_dynamic<uint16_t, MARKOV_RANK>(
            next_emb + row * MARKOV_RANK, emb_ub, MARKOV_RANK);
    }
}

}  // namespace markov_fused


namespace markov_fused {

static __aicore__ __attribute__((noinline)) void run_direct(__gm__ int64_t* args, uint32_t row) {
    using namespace topk_select_ascend_fp32;

    const uint32_t step = static_cast<uint32_t>(args[16]);
    const uint32_t query_width = static_cast<uint32_t>(args[19]);

    RowArgs r;
    r.row_in = sampling_data<float>(args, 0) + (row * query_width + step) * VOCAB;
    r.row_out_value = nullptr;
    r.row_out_index = nullptr;
    r.output_idx_offset = 0;
    r.valid_len = VOCAB;
    r.topk = TOPK;
    r.return_value = true;
    r.abort_when_nan_found = true;
    r.idx_oob_fill = INT32_MAX;
    r.value_oob_fill = -__builtin_inff();

    Kernel<SAMPLING_CONFIG>::run_to_ub(r);
    // args[8] is an unused read-only dependency anchor (confidence) so markov_confidence_all
    // executes inside step-2 markov_w2's AIV shadow instead of being deferred to step end.
    sample_publish_gather_ub(
        sampling_data<float>(args, 1),     // temperatures
        sampling_data<float>(args, 2),     // top_ps
        sampling_data<int32_t>(args, 3),   // offsets
        sampling_data<int32_t>(args, 4),   // positions
        sampling_data<int64_t>(args, 5),   // seeds
        sampling_data<int32_t>(args, 6),   // slots
        sampling_data<uint16_t>(args, 7),  // w1
        sampling_data<int32_t>(args, 9),   // tokens (draft_ids)
        sampling_data<int32_t>(args, 10),  // token_pool
        sampling_data<int32_t>(args, 11),  // index_pool
        sampling_data<float>(args, 12),    // prob_pool
        sampling_data<uint16_t>(args, 13), // next_emb
        row,
        step, query_width);
}

static __aicore__ __attribute__((noinline)) void run_shard(__gm__ int64_t* args, uint32_t worker) {
    using namespace topk_select_ascend_fp32;

    const uint32_t step = static_cast<uint32_t>(args[16]);
    const uint32_t query_width = static_cast<uint32_t>(args[19]);
    const uint32_t shards = static_cast<uint32_t>(args[17]);
    const uint32_t row = worker / shards;
    const uint32_t shard = worker % shards;
    const uint32_t shard_len = VOCAB / shards;
    const uint32_t shard_offset = shard * shard_len;

    RowArgs r;
    r.row_in = sampling_data<float>(args, 0) + (row * query_width + step) * VOCAB + shard_offset;
    r.row_out_value = sampling_data<float>(args, 14) + worker * TOPK;
    r.row_out_index = sampling_data<int32_t>(args, 15) + worker * TOPK;
    r.output_idx_offset = static_cast<int32_t>(shard_offset);
    r.valid_len = shard_len;
    r.topk = TOPK;
    r.return_value = true;
    r.abort_when_nan_found = true;
    r.idx_oob_fill = INT32_MAX;
    r.value_oob_fill = -__builtin_inff();

    Kernel<SAMPLING_CONFIG>::run(r);
}

static __aicore__ __attribute__((noinline)) void run_merge(__gm__ int64_t* args, uint32_t row) {
    using namespace topk_select_ascend_fp32;

    const uint32_t step = static_cast<uint32_t>(args[16]);
    const uint32_t query_width = static_cast<uint32_t>(args[19]);
    const uint32_t shards = static_cast<uint32_t>(args[17]);
    const uint32_t total_cand = shards * TOPK;

    __gm__ float* shard_vals = sampling_data<float>(args, 14) + row * total_cand;
    __gm__ uint32_t* shard_ids = sampling_data<uint32_t>(args, 15) + row * total_cand;

    Kernel<SAMPLING_CONFIG>::merge_from_gm_to_ub(shard_vals, shard_ids, total_cand, true);
    // args[8] is an unused read-only dependency anchor (confidence) so markov_confidence_all
    // executes inside step-2 markov_w2's AIV shadow instead of being deferred to step end.
    sample_publish_gather_ub(
        sampling_data<float>(args, 1),     // temperatures
        sampling_data<float>(args, 2),     // top_ps
        sampling_data<int32_t>(args, 3),   // offsets
        sampling_data<int32_t>(args, 4),   // positions
        sampling_data<int64_t>(args, 5),   // seeds
        sampling_data<int32_t>(args, 6),   // slots
        sampling_data<uint16_t>(args, 7),  // w1
        sampling_data<int32_t>(args, 9),   // tokens (draft_ids)
        sampling_data<int32_t>(args, 10),  // token_pool
        sampling_data<int32_t>(args, 11),  // index_pool
        sampling_data<float>(args, 12),    // prob_pool
        sampling_data<uint16_t>(args, 13), // next_emb
        row,
        step, query_width);
}

}  // namespace markov_fused

static __aicore__ void markov_topk_dispatch(__gm__ int64_t* args) {
    set_ctrl(sbitset0(get_ctrl(), 60));
    asc_init();
    const int64_t pc = asc_get_program_counter() & 0xFFFFFFFFFFFF;
    asc_icache_preload(reinterpret_cast<void*>(pc), 8);
    const uint32_t mode = static_cast<uint32_t>(args[18]);
    // One task per shard buffer row in stage 1, otherwise one per request.
    // Preserve the vocabulary partitions and merge order on smaller allocations.
    const auto* rows = reinterpret_cast<__gm__ Tensor*>(args[mode == 1u ? 14 : 1]);
    const uint32_t tasks = static_cast<uint32_t>(rows->shapes[0]);
    const uint32_t workers = get_block_num(args);
    for (uint32_t task = get_block_idx(args); task < tasks; task += workers) {
        if (mode == 0u) {
            markov_fused::run_direct(args, task);
        } else if (mode == 1u) {
            markov_fused::run_shard(args, task);
        } else {
            markov_fused::run_merge(args, task);
        }
        asc_sync_pipe(PIPE_ALL);
    }
}
