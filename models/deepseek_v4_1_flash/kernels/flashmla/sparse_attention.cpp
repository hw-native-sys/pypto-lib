// Adapted from the DeepSeek FlashMLA contributors' Ascend sparse-attention implementation:
// https://github.com/deepseek-ai/FlashMLA/tree/bfba1fdfafc28fd9eb9b8e91319033976339940c/csrc/ascend_kernels/prefill/sparse
// Upstream config.h and kernel_body.h provide the cube/vector pipeline, online softmax,
// and accumulation, including fused Q/O RoPE. This port adapts their pipeline to the
// PyPTO task ABI, model cache addressing and O-A's MXFP8 rounding and scale layout.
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

#include "intrinsic.h"
#include "tensor.h"

// Device-only parameter ABI for DeepSeek V4.1 FlashMLA.
#include <cstdint>
#include <limits>
#include <type_traits>
#include <kernel_operator.h>
#include <c_api/asc_simd.h>

using bf16 = bfloat16_t;
namespace flashmla {
enum class ModelType { V41, V41_FP4 };
template <ModelType T> struct RowFormat {
    static constexpr bool IS_FP4 = T == ModelType::V41_FP4;
    static constexpr unsigned D_QK = 512, QUANT_TILE_SIZE = IS_FP4 ? 16 : 32;
    static constexpr unsigned QUANT_BYTES = IS_FP4 ? 256 : 512;
    static constexpr unsigned NUM_SCALES_EACH_TOKEN = D_QK / QUANT_TILE_SIZE;
    static constexpr unsigned BYTES_PER_TOKEN = QUANT_BYTES + NUM_SCALES_EACH_TOKEN;
};
__aicore__ constexpr unsigned align_up(unsigned x, unsigned a) { return (x+a-1)/a*a; }
struct Params {
    __gm__ bf16 *q, *kv, *extra_kv;
    __gm__ int *indices, *extra_indices, *topk_length, *extra_topk_length;
    __gm__ float *attn_sink, *max_logits, *lse;
    __gm__ uint8_t *payload, *scales;
    __gm__ float *cos, *sin;
    uint32_t padded;
    uint32_t b, rows, extra_rows, topk, extra_topk;
    uint32_t stride_indices_b, stride_extra_indices_b, stride_q_b, stride_q_h_q, stride_o_b;
    float sm_scale;
};
} // namespace flashmla

static constexpr uint32_t NUM_UINT8_IN_VEC = 256 / sizeof(uint8_t);
static constexpr uint32_t NUM_BF16_IN_VEC = 256 / sizeof(bf16);
static constexpr uint32_t NUM_FLOAT_IN_VEC = 256 / sizeof(float);
static constexpr uint32_t NUM_UINT32_IN_VEC = 256 / sizeof(uint32_t);
static constexpr uint32_t NUM_UINT64_IN_VEC = 256 / sizeof(uint64_t);

namespace flashmla {

__aicore__ static constexpr uint32_t constexpr_max(uint32_t a, uint32_t b) {
    return a > b ? a : b;
}

__aicore__ static constexpr uint32_t constexpr_min(uint32_t a, uint32_t b) {
    return a < b ? a : b;
}

template<bool IS_DECODE, bool SWA=false>
struct Kernel {
static constexpr uint32_t H_Q = 64, H_Q_PER_AI_CORE = 64, MMA_M = 64;
static constexpr uint32_t INDEX_BLOCK_SIZE = 640;
static constexpr uint32_t O_QUANT_TILE_SIZE = 32;
static constexpr bool HAVE_FP4 = IS_DECODE;
static constexpr bool HAVE_ATTN_SINK = true;
static constexpr bool HAVE_Q_O_ROPE_AND_O_CAST = false;
static constexpr bool HAVE_Q_NORM = false;
static constexpr uint32_t NUM_HEAD_SPLITS = 1;
static constexpr ModelType MODEL_TYPE = ModelType::V41, EXTRA_MODEL_TYPE = ModelType::V41_FP4;
template<ModelType M> using KVCacheFormat = RowFormat<M>;
// Model parameters
static constexpr uint32_t D_QK = 512;
static constexpr uint32_t D_VO = 512;
static constexpr uint32_t D_ROPE = 64;
static constexpr uint32_t D_NOPE = D_QK - D_ROPE;
static constexpr uint32_t RESCALE_THRESHOLD = 6;   // O rescale+accumulation won't be triggered unless (cur_max - max_for_scale) * sm_scale > RESCALE_THRESHOLD
static constexpr uint32_t SCALE_GRAN = 32;
static constexpr uint32_t NUM_SCALES_PER_TOKEN = D_QK / SCALE_GRAN;
using FP8Format = KVCacheFormat<ModelType::V41>;
using FP4Format = KVCacheFormat<ModelType::V41_FP4>;
static_assert(FP8Format::BYTES_PER_TOKEN == 528 && FP4Format::BYTES_PER_TOKEN == 288);
// GM records stay compact; MTE2 destination rows must be aligned to 32 bytes.
static constexpr uint32_t FP8_UB_TOKEN_BYTES = align_up((uint32_t)FP8Format::BYTES_PER_TOKEN, 32u);
static constexpr uint32_t FP4_UB_TOKEN_BYTES = align_up((uint32_t)FP4Format::BYTES_PER_TOKEN, 32u);

// Tile size selection
static constexpr uint32_t NUM_VEC_CORE_PER_AI_CORE = 2;
static constexpr uint32_t MMA_M_PER_V = MMA_M / NUM_VEC_CORE_PER_AI_CORE;
static constexpr uint32_t B_TOPK = 64;
static constexpr uint32_t B_TOPK_PER_V = B_TOPK / NUM_VEC_CORE_PER_AI_CORE;
static_assert(INDEX_BLOCK_SIZE % B_TOPK == 0);

static constexpr uint32_t OUTPUT_FRAG_D_VO = 128;
static constexpr uint32_t NUM_OUTPUT_FRAG_BUFS = (IS_DECODE || SWA) ? 1 : 2;
static constexpr uint32_t NUM_OUTPUT_FRAGS = D_VO / OUTPUT_FRAG_D_VO;
static_assert(D_VO % OUTPUT_FRAG_D_VO == 0);

static constexpr uint32_t L12L0_TILE_SIZE = SWA ? 64 : 128;
static constexpr uint32_t NUM_L0A_BUFS = 4;

static constexpr uint32_t NUM_L1_Q_BUFS = 2;
static constexpr uint32_t NUM_L1_KV_BUFS = 4;
static constexpr uint32_t NUM_UB_KV_BUFS = !IS_DECODE ? 2 : 3;
// For prefill, NUM_UB_KV_BUFS = 2 measures consistently ~1% faster than 3. We suspect that more UB
// KV buffers create more bursts on the memory system and increase the tail latency, but we are not
// sure: the memory system is chaotic, so the 1% is hard to attribute to a single cause.
static constexpr uint32_t NUM_INDEX_BUFS = 4;    // Keep indices live across overlapping queries until softmax consumes them
static constexpr uint32_t NUM_SM_SCALE_DIV_RMS_BUFS = 4;    // We have a total pipeline depth of 8, and each q token has at least 2 blocks to process (controlled by the `max` in `_get_outer_loop_args`), so 8/2=4 bufs for sm_scale_div_rms is enough
static constexpr uint32_t NUM_ROPE_COS_SIN_BUFS = 4;    // The same reason as above
static constexpr uint32_t NUM_ROW_DENORM_BUFS = 2;  // 2 is enough since it's produced in `ACTIVATE(3, run_get_final_lse_and_denorm);` and consumed in o copy out stage 1 or 2 (`ACTIVATE(1, run_o_copy_out)` or `ACTIVATE(0, run_o_copy_out)`), and `ACTIVATE(0, run_o_copy_out)` runs before `ACTIVATE(3, run_get_final_lse_and_denorm);` in the systolic array loop.

// Q fragment on UB, used when Q RoPE / Q norm is enabled
static constexpr uint32_t Q_FRAG_D_QK = 128;
static constexpr uint32_t NUM_UB_Q_FRAG_BUFS = 2;
static constexpr uint32_t NUM_Q_FRAGS = D_QK / Q_FRAG_D_QK;
static_assert(D_QK % Q_FRAG_D_QK == 0);

static constexpr uint32_t FRACTAL_H = 16;   // In number of rows
static constexpr uint32_t FRACTAL_W = 16;   // In number of elements

using gathered_kv_t = std::conditional_t<IS_DECODE, float8_e4m3_t, bf16>;
struct UnifiedBufferMemoryPlan {
    float output_accum[NUM_OUTPUT_FRAGS][MMA_M_PER_V * OUTPUT_FRAG_D_VO];
    float cur_output_frag[NUM_OUTPUT_FRAG_BUFS][MMA_M_PER_V][OUTPUT_FRAG_D_VO];

    gathered_kv_t gathered_kv[NUM_UB_KV_BUFS][B_TOPK_PER_V][IS_DECODE ? FP8_UB_TOKEN_BYTES : D_VO];
    bf16 gathered_kv_in_nz[(B_TOPK_PER_V+1)*D_VO];    // Add extra padding to avoid bank conflict during nd->nz

    float p[MMA_M_PER_V*B_TOPK];

    float attn_sink[HAVE_ATTN_SINK ? MMA_M_PER_V : 0];

    // The following two row_max are NOT scaled (NOT multiplied by sm_scale)
    float row_max[2][constexpr_max(MMA_M_PER_V, NUM_FLOAT_IN_VEC)];    // row0 row1 row2 ...
    float row_max_for_o[2][constexpr_max(MMA_M_PER_V, NUM_FLOAT_IN_VEC)];

    // One vector of [8 rows][8 column pairs] partial sums per 8 rows: row_sum[:, 0:8] are the pair sums that form row0,
    // row_sum[:, 8:16] are the pair sums for row1, and so on.
    float row_sum[2][(MMA_M_PER_V/8)*NUM_FLOAT_IN_VEC];
    float row_denorm[NUM_ROW_DENORM_BUFS][4*NUM_FLOAT_IN_VEC];  // For cases where `HAVE_Q_O_ROPE_AND_O_CAST` is true, each number is repeated for 4 times. Otherwise, no repeat. Use 4*NUM_FLOAT_IN_VEC instead of `constexpr_max` because we always write 4 `vector_float` into `row_denorm` regarding `MMA_M_PER_V`

    float row_rescale_factor[2][2][NUM_FLOAT_IN_VEC];   // row0 row1 row2 ..., not defined for KV block0 in each q token

    int32_t indices[INDEX_BLOCK_SIZE];

    // Indices after transformation
    // We pack every two KV tokens together and use one MTE2 copy (who has two rows) to copy them in together
    // The SIMD VF (process_kv_index_vf) is responsible for generating base pointers and strides for the MTE2 copy
    // Re-calculated as long as kv_block_idx % INDEX_BLOCK_SIZE == 0
    // All indices are being viewed and processed as uint32, so that negative invalid indices will be converted to numbers > INT_MAX and we only need to check whether a index is >= params.s_kv to see whether it's valid
    // All gathers for the previous address group are issued before process_kv_index_vf
    // can replace it, so one address buffer is sufficient.
    // Softmax consumes smaller_indices/larger_indices later and needs multiple index buffers.
    int64_t global_kv_ptr_offset[INDEX_BLOCK_SIZE / 2];
    int64_t src_stride_in_gather2[INDEX_BLOCK_SIZE / 2];
    uint32_t smaller_indices[NUM_INDEX_BUFS][INDEX_BLOCK_SIZE / 2];
    uint32_t larger_indices[NUM_INDEX_BUFS][INDEX_BLOCK_SIZE / 2];
    alignas(32) uint32_t window_is_contiguous;
    static_assert((INDEX_BLOCK_SIZE/2) % 8 == 0);

    // The reading may OOB for `D_ROPE/2` floats, so this array should never be put at the end of UB
    alignas(32) float rope_cos_sin_buf[HAVE_Q_O_ROPE_AND_O_CAST ? NUM_ROPE_COS_SIN_BUFS : 0][D_ROPE];

    // Originally, we'd like to prevent NaN appearing in `gathered_kv` by:
    //  - Filling `gathered_kv` by valid values at the beginning of the kernel
    //  - When a token is invalid, skip its gather
    // This keeps values in `gathered_kv` always valid.
    // However, packed FP4 bytes can be NaN encodings when interpreted as FP8. So we separate fp4 and fp8's raw slots to avoid this.
    uint8_t gathered_kv_fp4[HAVE_FP4 ? NUM_UB_KV_BUFS : 0][B_TOPK_PER_V][FP4_UB_TOKEN_BYTES];

    // An scratch for dequant VF.
    uint8_t vf_scratchpad[
        constexpr_max(
            (IS_DECODE ? B_TOPK_PER_V : 0) * NUM_SCALES_PER_TOKEN * sizeof(bf16),   // For FP8 KV dequant
            (IS_DECODE && HAVE_FP4 ? B_TOPK_PER_V : 0) * FP4Format::NUM_SCALES_EACH_TOKEN * sizeof(bf16)    // For FP4 KV dequant
        )
    ];

    // Per-fragment scratch: BF16 group maxima, then reciprocal scales.
    alignas(32) float o_block_max[MMA_M_PER_V * (D_VO / SCALE_GRAN) * 4];

    alignas(32) uint8_t o_scale_factors[MMA_M_PER_V * (D_VO / SCALE_GRAN)];

    alignas(32) bf16 q_frag[HAVE_Q_O_ROPE_AND_O_CAST ? NUM_UB_Q_FRAG_BUFS : 0][MMA_M_PER_V * Q_FRAG_D_QK]; // In NZ layout

    alignas(32) float q_norm_accum_wksp[HAVE_Q_O_ROPE_AND_O_CAST ? (MMA_M_PER_V/4) * NUM_FLOAT_IN_VEC : 0];
    alignas(32) float sm_scale_div_rms[HAVE_Q_O_ROPE_AND_O_CAST ? NUM_SM_SCALE_DIV_RMS_BUFS : 0][constexpr_max(MMA_M_PER_V, NUM_FLOAT_IN_VEC)]; // One value per head

    alignas(32) bf16 query_tail[MMA_M_PER_V * 64];
    alignas(32) float angles[4][64];
    alignas(64) uint32_t live_ends[16];
    alignas(64) float row_max_max_delta[2][2];  // Must be put at the end to guarantee alignment of the previous arrays. alignas(64) makes it cover a cache line, which `asc_ub_dcci_single` requires
};
// PyPTO uses the SDK's default VF spill reservation, unlike the native launch.
static_assert(sizeof(UnifiedBufferMemoryPlan) <= 248 * 1024);

struct SSBufferMemoryPlan {
    uint32_t is_rescale_triggered[8][8][NUM_VEC_CORE_PER_AI_CORE];    // Allocate 8 slots for job_idx and 8 slots for kv_block_idx so that there will be no data race
    alignas(64) uint32_t live_ends[64];
};

// The persistent percounter executor owns SSBUF [2048, 3072).
static_assert(sizeof(SSBufferMemoryPlan) <= 2048);

struct CrossCoreFlags {
    // C -> V
    static constexpr uint32_t UBUF_P_FULL = 0;
    static constexpr uint32_t L1_S_EMPTY = 1;
    static constexpr uint32_t SS_BUFFER_FULL_C2V = 2;
    static constexpr uint32_t UBUF_O_FRAG_FULL = (IS_DECODE || SWA) ? 4 : 3;     // [NUM_OUTPUT_FRAG_BUFS]
    static constexpr uint32_t UBUF_O_ACCUM_FULL = UBUF_O_FRAG_FULL + NUM_OUTPUT_FRAG_BUFS;  // [NUM_OUTPUT_FRAGS]
    static constexpr uint32_t L1_KV_BUF_EMPTY = UBUF_O_ACCUM_FULL + NUM_OUTPUT_FRAGS;       // [NUM_L1_KV_BUFS]
    static constexpr uint32_t UBUF_Q_FRAG_FULL = L1_KV_BUF_EMPTY + NUM_L1_KV_BUFS;          // [NUM_UB_Q_FRAG_BUFS]
    static_assert(UBUF_Q_FRAG_FULL + NUM_UB_Q_FRAG_BUFS <= 16);
    // V -> C
    static constexpr uint32_t UBUF_P_EMPTY = 0;
    static constexpr uint32_t L1_S_FULL = 1;
    static constexpr uint32_t SS_BUFFER_FULL_V2C = 2;
    static constexpr uint32_t UBUF_O_FRAG_EMPTY = (IS_DECODE || SWA) ? 4 : 3;    // [NUM_OUTPUT_FRAG_BUFS]
    static constexpr uint32_t UBUF_O_ACCUM_EMPTY = UBUF_O_FRAG_EMPTY + NUM_OUTPUT_FRAG_BUFS;// [NUM_OUTPUT_FRAGS]
    static constexpr uint32_t L1_KV_BUF_FULL = UBUF_O_ACCUM_EMPTY + NUM_OUTPUT_FRAGS;       // [NUM_L1_KV_BUFS]
    static constexpr uint32_t UBUF_Q_FRAG_EMPTY = L1_KV_BUF_FULL + NUM_L1_KV_BUFS;          // [NUM_UB_Q_FRAG_BUFS]
    static constexpr uint32_t L1_Q_ROPE_FRAG_FULL = UBUF_Q_FRAG_EMPTY + NUM_UB_Q_FRAG_BUFS;
    static_assert(L1_Q_ROPE_FRAG_FULL < 16);
};

struct VectorCoreFlags {
    // V -> MTE3
    static constexpr uint32_t S_FULL = 0;
    static constexpr uint32_t Q_FRAG_BUF_FULL = 1;  // [NUM_UB_Q_FRAG_BUFS]
    // MTE3 -> V
    static constexpr uint32_t Q_FRAG_BUF_EMPTY = 0; // [NUM_UB_Q_FRAG_BUFS]
    // V -> MTE2
    static constexpr uint32_t ROPE_COS_SIN_BUF_EMPTY = 0;    // [NUM_ROPE_COS_SIN_BUFS]
    // MTE2 -> V
    static constexpr uint32_t ATTN_SINK_FULL = 0;
    static constexpr uint32_t ROPE_COS_SIN_BUF_FULL = 1;    // [NUM_ROPE_COS_SIN_BUFS]
    // V -> S
    static constexpr uint32_t ROW_MAX_MAX_DELTA_FULL = 0;
    // MTE3 -> MTE2
    static constexpr uint32_t ATTN_SCORE_FULL = 0;
};

struct VectorCoreBufIDs {
    static constexpr uint32_t RAW_INDICES = 0;
    static constexpr uint32_t PROCESSED_INDICES = 1;
    static constexpr uint32_t FINAL_LOGITS_LSE = 2; // [2]
    static constexpr uint32_t O_ACCUM = 4;  // [D_VO / OUTPUT_FRAG_D_VO] = [4]
    static constexpr uint32_t GATHERED_KV = 24; // [NUM_UB_KV_BUFS]
    static constexpr uint32_t KV_IN_NZ = 28;
};

struct CubeCoreFlags {
    // MTE2 -> MTE1
    static constexpr uint32_t L1_Q_FULL = 0;    // [2]
    // MTE1 -> MTE2
    static constexpr uint32_t L1_Q_EMPTY = 0;   // [2]
    // M -> FIX
    static constexpr uint32_t L0C_O_FULL = 0;
    // FIX -> M
    static constexpr uint32_t L0C_O_EMPTY = 0;
};

struct CubeCoreBufIDs {
    static constexpr uint32_t L0A_BUF = 0;
    static constexpr uint32_t L0B_BUF = L0A_BUF + NUM_L0A_BUFS;
};

struct InterCoreFlags {
    static constexpr uint32_t SYNC_BEFORE_SF_TRANSPOSE = 0;
};

template<ModelType CACHE_MODEL_TYPE = MODEL_TYPE>
static __simd_vf__ void process_kv_index_vf(__ubuf__ UnifiedBufferMemoryPlan& ub_buf, uint32_t index_buf_idx, uint32_t s_kv, uint32_t stride_kv_block, int valid_len, uint32_t row_bytes);
static __simd_vf__ void clear_kv_buf_vf(__ubuf__ UnifiedBufferMemoryPlan& ub_buf, uint32_t kv_buf_idx);
static __simd_vf__ void kv_nd2nz_for_prefill_vf(__ubuf__ UnifiedBufferMemoryPlan& ub_buf, uint32_t kv_buf_idx);
template<ModelType CACHE_MODEL_TYPE = MODEL_TYPE>
static __simd_vf__ void kv_dequant_and_nd2nz_for_decode_vf(__ubuf__ UnifiedBufferMemoryPlan& ub_buf, uint32_t kv_buf_idx);

template<bool IS_BLOCK0> static __simd_vf__ void softmax_vf(__ubuf__ UnifiedBufferMemoryPlan& ub_buf, float sm_scale, uint32_t job_idx, uint32_t kv_block_idx, uint32_t index_buf_idx, uint32_t ub_indices_arr_offset, uint32_t s_kv, uint32_t subblock_idx, bool check_partial_tile);
template<bool PERFORM_ADD> static __simd_vf__ void add_and_scale_o_vf(__ubuf__ UnifiedBufferMemoryPlan& ub_buf, uint32_t output_frag_idx, uint32_t cur_o_frag_buf_idx, float sm_scale, uint32_t job_idx, uint32_t kv_block_idx);
static __simd_vf__ void get_final_lse_and_denorm_vf(__ubuf__ UnifiedBufferMemoryPlan& ub_buf, uint32_t job_idx, float sm_scale);

template<bool HAVE_PREVIOUS_OUTPUT_ACCUM> static __simd_vf__ void output_stage0(__ubuf__ UnifiedBufferMemoryPlan& ub_buf, uint32_t output_frag_idx, uint32_t cur_o_frag_buf_idx, uint32_t job_idx);
template<bool HAVE_PREVIOUS_OUTPUT_ACCUM> static __simd_vf__ void output_stage1(__ubuf__ UnifiedBufferMemoryPlan& ub_buf, uint32_t job_idx, uint32_t rope_cos_sin_buf_idx);
static __simd_vf__ void prefill_stage2(__ubuf__ UnifiedBufferMemoryPlan& ub_buf, uint32_t job_idx);
template<bool HAVE_PREVIOUS_OUTPUT_ACCUM, bool ROTARY> static __simd_vf__ void emit_output_vf(__ubuf__ UnifiedBufferMemoryPlan& ub_buf, uint32_t output_frag_idx, uint32_t cur_o_frag_buf_idx, uint32_t job_idx);
static __simd_vf__ void output_stage2(__ubuf__ UnifiedBufferMemoryPlan& ub_buf);

static __aicore__ __attribute__((always_inline)) inline void run(const Params& params, uint32_t worker, uint32_t workers, uint32_t lane);
};

}

// The O-A input has extra rows on some decode shapes. Clear both MX fields there.
namespace flashmla::output {
#if defined(__DAV_VEC__)
__simd_vf__ void clear_pad_vf(__ubuf__ uint8_t* scratch) {
    auto full = asc_create_mask_b8(PAT_ALL);
    vector_uint8_t zero;
    asc_duplicate_scalar(zero, uint8_t(0));
    for (uint16_t block = 0; block < 16; ++block)
        asc_storealign(scratch, zero, block * 256, full);
}

__aicore__ inline void pad(const Params& p, unsigned worker, unsigned workers, unsigned lane) {
    if (p.b + worker >= p.padded) return;
    // Each AIV owns 32 heads. The accumulator scratch is dead after the final pipeline barrier.
    auto zeros = (__ubuf__ uint8_t*)0;
    clear_pad_vf(zeros);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID7);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID7);
    for (unsigned row = p.b + worker; row < p.padded; row += workers) {
        for (unsigned frag = 0; frag < 4; ++frag) {
            auto payload = p.payload + uint64_t(row) * p.stride_o_b + lane * 32 * 512 + frag * 128;
            auto scales = p.scales + uint64_t(row) * 1024 + (frag * 64 + lane * 32) * 4;
            asc_copy_ub2gm_align(payload, zeros, 32, 128, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 512, 128);
            asc_copy_ub2gm_align(scales, zeros, 128);
        }
    }
}
#endif
} // namespace flashmla::output

// int32 * int32 -> int64
[[maybe_unused]] __simd_callee__ inline void asc_mul(vector_int64_t &dst0, vector_int64_t &dst1, vector_int32_t src0, vector_int32_t src1, vector_bool mask) {
    vector_int32_t dst_lo32bit, dst_hi32bit;
    asc_mull(dst_lo32bit, dst_hi32bit, src0, src1, mask);
    asc_intlv(*(vector_int32_t*)&dst0, *(vector_int32_t*)&dst1, dst_lo32bit, dst_hi32bit);
}

[[maybe_unused]] __simd_callee__ inline void asc_duplicate_scalar(vector_int64_t &dst, int32_t src_lo32bit, int32_t src_hi32bit) {
    vector_int32_t src_lo32bit_vec, src_hi32bit_vec;
    asc_duplicate_scalar(src_lo32bit_vec, src_lo32bit);
    asc_duplicate_scalar(src_hi32bit_vec, src_hi32bit);
    vector_int64_t tmp;
    asc_intlv(*(vector_int32_t*)&dst, *(vector_int32_t*)&tmp, src_lo32bit_vec, src_hi32bit_vec);
}

// int32 * int32 + int64 (bias_lo, bias_hi) -> int64
// Return the lo & hi 32bit of the result
[[maybe_unused]] __simd_callee__ inline void asc_mul_and_add_wo_intlv(vector_int32_t &dst_lo32bit, vector_int32_t &dst_hi32bit, vector_int32_t src0, vector_int32_t src1, vector_int32_t bias_lo, vector_int32_t bias_hi, vector_bool mask) {
    asc_mull(dst_lo32bit, dst_hi32bit, src0, src1, mask);
    vector_bool carry;
    asc_add(carry, dst_lo32bit, dst_lo32bit, bias_lo, mask);
    asc_addc(carry, dst_hi32bit, dst_hi32bit, bias_hi, carry, mask);
}

// int32 * int32 + int64 (bias_lo, bias_hi) -> int64
// dst0 is the first half part of the result, and dst1 is the second half part of the result
[[maybe_unused]] __simd_callee__ inline void asc_mul_and_add(vector_int64_t &dst0, vector_int64_t &dst1, vector_int32_t src0, vector_int32_t src1, vector_int32_t bias_lo, vector_int32_t bias_hi, vector_bool mask) {
    vector_int32_t dst_lo32bit, dst_hi32bit;
    asc_mul_and_add_wo_intlv(dst_lo32bit, dst_hi32bit, src0, src1, bias_lo, bias_hi, mask);
    asc_intlv(*(vector_int32_t*)&dst0, *(vector_int32_t*)&dst1, dst_lo32bit, dst_hi32bit);
}

[[maybe_unused]] __simd_callee__ inline void asc_storealign_postupdate_i64x2(__ubuf__ int64_t* &dst_ptr, const vector_int64_t &src0, const vector_int64_t &src1, vector_bool full_mask) {
    asc_storealign_postupdate(
        (__ubuf__ int32_t*&)dst_ptr,
        *(vector_int32_t*)&src0,
        NUM_UINT64_IN_VEC * 2,
        full_mask
    );
    asc_storealign_postupdate(
        (__ubuf__ int32_t*&)dst_ptr,
        *(vector_int32_t*)&src1,
        NUM_UINT64_IN_VEC * 2,
        full_mask
    );
}

// Return (t+1) >= MOD ? t+1-MOD : t+1
template<uint32_t MOD>
__aicore__ inline void advance_ring(uint32_t &t) {
    t += 1;
    t = (t >= MOD ? t - MOD : t);
}

template<pipe_t PIPE>
__aicore__ inline void cross_core_set_flag_2aiv(uint32_t flag_id) {
    if ASC_IS_AIC {
        AscendC::CrossCoreSetFlag<4, PIPE>(flag_id);
        AscendC::CrossCoreSetFlag<4, PIPE>(flag_id + 16);
    }
}

template<pipe_t PIPE>
__aicore__ inline void cross_core_wait_flag_2aiv(uint32_t flag_id) {
    if ASC_IS_AIC {
        AscendC::CrossCoreWaitFlag<4, PIPE>(flag_id);
        AscendC::CrossCoreWaitFlag<4, PIPE>(flag_id + 16);
    }
}

namespace flashmla {

template<bool IS_DECODE, bool SWA>
template<ModelType CACHE_MODEL_TYPE>
__simd_vf__ void Kernel<IS_DECODE,SWA>::process_kv_index_vf(
    __ubuf__ UnifiedBufferMemoryPlan& ub_buf, uint32_t index_buf_idx, uint32_t s_kv,
    uint32_t stride_unused, int32_t valid_len, uint32_t row_bytes
) {
    vector_bool full_mask = asc_create_mask_b32(PAT_ALL);
    vector_int32_t full_stride_vec;
    asc_duplicate_scalar(full_stride_vec, row_bytes);
    vector_int32_t rel_offset_even, rel_offset_odd;
    asc_arange(rel_offset_even, 0);
    asc_arange(rel_offset_odd, NUM_UINT32_IN_VEC);
    asc_deintlv(rel_offset_even, rel_offset_odd, rel_offset_even, rel_offset_odd);

    __ubuf__ int32_t* cur_indices_ptr = ub_buf.indices;
    __ubuf__ uint32_t* cur_smaller_indices_ptr = ub_buf.smaller_indices[index_buf_idx];
    __ubuf__ uint32_t* cur_larger_indices_ptr = ub_buf.larger_indices[index_buf_idx];
    __ubuf__ int64_t* cur_global_kv_offset_ptr = ub_buf.global_kv_ptr_offset;
    __ubuf__ int64_t* cur_src_stride_in_gather2_ptr = ub_buf.src_stride_in_gather2;

    static_assert(INDEX_BLOCK_SIZE % (NUM_UINT32_IN_VEC*2) == 0);
    uint16_t num_index_vecs = INDEX_BLOCK_SIZE / NUM_UINT32_IN_VEC;
    if constexpr (IS_DECODE) {
        // Process only the index vectors consumed by this cache segment.
        // Keep one pair for an empty segment.
        uint32_t num_indices = valid_len > 0 ? (uint32_t)valid_len : 1u;
        num_indices = num_indices < INDEX_BLOCK_SIZE ? num_indices : INDEX_BLOCK_SIZE;
        num_index_vecs = ((num_indices + 2*NUM_UINT32_IN_VEC - 1) / (2*NUM_UINT32_IN_VEC)) * 2;
    }
    #pragma unroll 1
    for (uint16_t i = 0; i < num_index_vecs; i += 2) {
        // Load indices from UB
        vector_int32_t cur_indices_lo, cur_indices_hi;
        asc_loadalign_postupdate(
            cur_indices_lo,
            cur_indices_ptr,
            NUM_UINT32_IN_VEC
        );
        asc_loadalign_postupdate(
            cur_indices_hi,
            cur_indices_ptr,
            NUM_UINT32_IN_VEC
        );

        // Deinterleave indices. Group them by odd/even
        vector_uint32_t cur_indices_odd, cur_indices_even;
        asc_deintlv(cur_indices_even, cur_indices_odd, *(vector_uint32_t*)&cur_indices_lo, *(vector_uint32_t*)&cur_indices_hi);

        // Mask by `valid_len`
        vector_bool is_invalid_even, is_invalid_odd;
        asc_ge_scalar(is_invalid_even, *(vector_int32_t*)&rel_offset_even, valid_len, full_mask);
        asc_ge_scalar(is_invalid_odd, *(vector_int32_t*)&rel_offset_odd, valid_len, full_mask);
        vdup(cur_indices_even, s_kv, is_invalid_even, MODE_MERGING);
        vdup(cur_indices_odd, s_kv, is_invalid_odd, MODE_MERGING);
        valid_len -= (int32_t)NUM_UINT32_IN_VEC*2;

        // Resolve smaller & larger indices from odd & even indices
        vector_uint32_t cur_indices_smaller, cur_indices_larger;
        asc_min(cur_indices_smaller, cur_indices_even, cur_indices_odd, full_mask);
        asc_max(cur_indices_larger, cur_indices_even, cur_indices_odd, full_mask);

        if constexpr (IS_DECODE) {
            if (row_bytes == FP8Format::BYTES_PER_TOKEN && i == 0) {
                // A full SWA window is often physically consecutive. Certify every pair,
                // including the last row and bounds, before collapsing its 16 DMA pairs.
                vector_uint32_t d0, d1, dmin, dmax, last, one, zero;
                vector_bool equal, valid, ok;
                asc_sub(d0, cur_indices_smaller, (vector_uint32_t &)rel_offset_even, full_mask);
                asc_sub(d1, cur_indices_larger, (vector_uint32_t &)rel_offset_odd, full_mask);
                asc_min(dmin, d0, d1, full_mask);
                asc_max(dmax, d0, d1, full_mask);
                asc_reduce_min(dmin, dmin, full_mask);
                asc_reduce_max(dmax, dmax, full_mask);
                asc_reduce_max(last, cur_indices_larger, full_mask);
                asc_eq(equal, dmin, dmax, full_mask);
                asc_lt_scalar(valid, last, s_kv, full_mask);
                asc_and(ok, equal, valid, full_mask);
                asc_duplicate_scalar(one, 1u);
                asc_duplicate_scalar(zero, 0u);
                asc_select(one, one, zero, ok);
                asc_storealign_1st(&ub_buf.window_is_contiguous, one);
            }
        }
        // Get validness mask
        vector_bool is_valid_larger;
        asc_lt_scalar(is_valid_larger, cur_indices_larger, s_kv, full_mask);    // [INT_MIN, -1] will be wrapped to [INT_MAX+1, UINT_MAX] after converison, so we only have to compare the uint32_t-interpreted `cur_indices` with `s_kv`

        // Calculate global ptr offset
        vector_int64_t global_ptr_offset_lo, global_ptr_offset_hi;
        vector_int64_t src_stride_lo, src_stride_hi;
        {
            // Prefill
            // global_ptr_offset = indices_smaller * (D_QK * sizeof(bf16))
            asc_min_scalar(cur_indices_smaller, cur_indices_smaller, s_kv, full_mask);  // The `global_ptr_offset` of positions where both smaller & larger indices are invalid will be s_kv * (D_QK * sizeof(bf16))
            asc_mul(global_ptr_offset_lo, global_ptr_offset_hi, *(vector_int32_t*)&cur_indices_smaller, full_stride_vec, full_mask);
            vector_int32_t cur_indices_absdiff;
            asc_sub(cur_indices_absdiff, *(vector_int32_t*)&cur_indices_larger, *(vector_int32_t*)&cur_indices_smaller, is_valid_larger);
            asc_mul(src_stride_lo, src_stride_hi, cur_indices_absdiff, full_stride_vec, full_mask);
        }

        asc_storealign_postupdate(
            cur_smaller_indices_ptr,
            cur_indices_smaller,
            NUM_UINT32_IN_VEC,
            full_mask
        );
        asc_storealign_postupdate(
            cur_larger_indices_ptr,
            cur_indices_larger,
            NUM_UINT32_IN_VEC,
            full_mask
        );
        asc_storealign_postupdate_i64x2(cur_global_kv_offset_ptr, global_ptr_offset_lo, global_ptr_offset_hi, full_mask);
        asc_storealign_postupdate_i64x2(cur_src_stride_in_gather2_ptr, src_stride_lo, src_stride_hi, full_mask);
    }
}

template<bool IS_DECODE, bool SWA>
__simd_vf__ void Kernel<IS_DECODE,SWA>::clear_kv_buf_vf(__ubuf__ UnifiedBufferMemoryPlan& ub_buf, uint32_t kv_buf_idx) {
    auto full_mask = asc_create_mask_b16(PAT_ALL);
    // No matter what `gathered_kv_t` is, we view the array as `bfloat16` to simplify code
    vector_bf16 zeros_vec;
    asc_duplicate_scalar(zeros_vec, bfloat16_t(0.0f), full_mask);
    __ubuf__ bf16* cur_ptr = (__ubuf__ bf16*)ub_buf.gathered_kv[kv_buf_idx][0];
    #pragma unroll 1
    for (uint16_t i = 0; i < sizeof(ub_buf.gathered_kv[kv_buf_idx]) / 256; ++i) {
        asc_storealign_postupdate(cur_ptr, zeros_vec, NUM_BF16_IN_VEC, full_mask);
    }
    if constexpr (HAVE_FP4) {
        __ubuf__ bf16* fp4_ptr = (__ubuf__ bf16*)ub_buf.gathered_kv_fp4[kv_buf_idx][0];
        #pragma unroll 1
        for (uint16_t i = 0; i < sizeof(ub_buf.gathered_kv_fp4[kv_buf_idx]) / 256; ++i)
            asc_storealign_postupdate(fp4_ptr, zeros_vec, NUM_BF16_IN_VEC, full_mask);
    }

}

template<bool IS_DECODE, bool SWA>
__simd_vf__ void Kernel<IS_DECODE,SWA>::kv_nd2nz_for_prefill_vf(__ubuf__ UnifiedBufferMemoryPlan& ub_buf, uint32_t kv_buf_idx) {
    auto full_mask = asc_create_mask_b16(PAT_ALL);
    __ubuf__ bf16* cur_gathered_kv_ptr = ub_buf.gathered_kv[kv_buf_idx][0];
    __ubuf__ bf16* cur_gathered_kv_in_nz_ptr_0 = ub_buf.gathered_kv_in_nz;
    __ubuf__ bf16* cur_gathered_kv_in_nz_ptr_1 = cur_gathered_kv_in_nz_ptr_0 + (B_TOPK_PER_V+1)*NUM_BF16_IN_VEC;

    // asc_storealign_postupdate is buggy, it won't update the pointer, since CANN forgets to pass the pointer as reference
    // As a result we have to use `vsstb`
    asc_store_align_config_post config;
    config.block_stride = B_TOPK_PER_V+1;
    config.repeat_stride = FRACTAL_W*sizeof(bf16) / 32;
    asc_store_align_config_post config_last_row;
    config_last_row.block_stride = B_TOPK_PER_V+1;
    config_last_row.repeat_stride = ((B_TOPK_PER_V+1)*NUM_BF16_IN_VEC*2 - (B_TOPK_PER_V-1)*FRACTAL_W)*sizeof(bf16) / 32;

    /*
    Explanation about the loop structure below:
    - `vsstb` only accepts positive `offset` for "post_update", so we must find an order which only increases (instead of decreases) `cur_gathered_kv_in_nz_ptr`. This is why we use a column (head dim) major loop layout.
    - To balance traffic between two bank groups, we process two adjacent `NUM_BF16_IN_VEC` elements together so that two 256B bank groups are interleaved
    */
    #pragma unroll 1
    for (uint16_t j = 0; j < D_VO / NUM_BF16_IN_VEC; j += 2) {
        #pragma unroll
        for (uint16_t i = 0; i < B_TOPK_PER_V; ++i) {
            vector_bfloat16_t cur_data[2];

            asc_loadalign_postupdate(
                cur_data[0],
                cur_gathered_kv_ptr,
                NUM_BF16_IN_VEC
            );
            asc_loadalign_postupdate(
                cur_data[1],
                cur_gathered_kv_ptr,
                i+1 == B_TOPK_PER_V ? -(int)((B_TOPK_PER_V-1)*D_QK) + (int)NUM_BF16_IN_VEC : (int)(D_QK - NUM_BF16_IN_VEC)
            );
            int32_t cur_config = i+1 == B_TOPK_PER_V ? config_last_row.config : config.config;
            vsstb(
                cur_data[0],
                cur_gathered_kv_in_nz_ptr_0,
                cur_config,
                full_mask,
                POST_UPDATE
            );
            vsstb(
                cur_data[1],
                cur_gathered_kv_in_nz_ptr_1,
                cur_config,
                full_mask,
                POST_UPDATE
            );
        }
    }
}

template<bool IS_DECODE, bool SWA>
template<ModelType CACHE_MODEL_TYPE>
__simd_vf__ void Kernel<IS_DECODE,SWA>::kv_dequant_and_nd2nz_for_decode_vf(__ubuf__ UnifiedBufferMemoryPlan& ub_buf, uint32_t kv_buf_idx) {
    if constexpr (CACHE_MODEL_TYPE == ModelType::V41_FP4) {
        static_assert(HAVE_FP4 && FP4Format::D_QK == D_QK && FP4Format::QUANT_TILE_SIZE == 16);
        // V4.1 FP4: all 512 dimensions use E2M1 (even dimension in the low nibble),
        // with one E4M3 scale per 16 dimensions, including RoPE.
        auto full_mask = asc_create_mask_b8(PAT_ALL);
        __ubuf__ fp8_e4m3fn_t* cur_raw_scales_ptr = (__ubuf__ fp8_e4m3fn_t*)ub_buf.gathered_kv_fp4[kv_buf_idx][0] + FP4Format::QUANT_BYTES;
        __ubuf__ bf16* cur_dst_scales_ptr = (__ubuf__ bf16*)ub_buf.vf_scratchpad;
        constexpr uint32_t SCALE_LOAD_BLOCK_SIZE = FP4_UB_TOKEN_BYTES / 32;
        constexpr uint32_t SCALE_LOAD_REPEAT_SIZE = 8 * (FP4_UB_TOKEN_BYTES / 32);
        constexpr uint32_t SCALE_LOAD_CTRL = (SCALE_LOAD_BLOCK_SIZE << 16u | SCALE_LOAD_REPEAT_SIZE & 0xFFFFu);
        #pragma unroll
        for (uint16_t row = 0; row < B_TOPK_PER_V; row += 8) {
            vector_fp8_e4m3fn_t packed;
            vsldb(packed, cur_raw_scales_ptr, SCALE_LOAD_CTRL, full_mask, POST_UPDATE);
            vector_float p0, p1, p2, p3;
            asc_e4m32float(p0, packed, full_mask, ASC_DISPERSE_FIRST_QUARTER);
            asc_e4m32float(p1, packed, full_mask, ASC_DISPERSE_SECOND_QUARTER);
            asc_e4m32float(p2, packed, full_mask, ASC_DISPERSE_THIRD_QUARTER);
            asc_e4m32float(p3, packed, full_mask, ASC_DISPERSE_FOURTH_QUARTER);
            vector_uint32_t b0, b2;
            asc_shiftright_scalar(b0, (vector_uint32_t&)p0, 16, full_mask);
            asc_or(b0, b0, (vector_uint32_t&)p1, full_mask);
            asc_shiftright_scalar(b2, (vector_uint32_t&)p2, 16, full_mask);
            asc_or(b2, b2, (vector_uint32_t&)p3, full_mask);
            asc_storealign_intlv((__ubuf__ uint32_t*)(cur_dst_scales_ptr + row * FP4Format::NUM_SCALES_EACH_TOKEN), b0, b2);
        }
        asc_mem_bar(VST_VLD);

        auto none_mask = asc_create_mask_b16(PAT_ALLF);
        asc_store_align_config_post config;
        config.block_stride = B_TOPK_PER_V + 1;
        config.repeat_stride = (B_TOPK_PER_V + 1) * (256 / 32);
        __ubuf__ fp4x2_e2m1_t* cur_payload_ptr = (__ubuf__ fp4x2_e2m1_t*)ub_buf.gathered_kv_fp4[kv_buf_idx][0];
        __ubuf__ bf16* cur_scales_ptr = (__ubuf__ bf16*)ub_buf.vf_scratchpad;
        __ubuf__ bf16* cur_dst_ptr = ub_buf.gathered_kv_in_nz;
        #pragma unroll 1
        for (uint16_t row = 0; row < B_TOPK_PER_V; ++row) {
            #pragma unroll
            for (uint16_t chunk = 0; chunk < D_QK / NUM_BF16_IN_VEC; ++chunk) {
                vector_bf16 scale, values;
                asc_loadalign_brc_elem2datablock_postupdate(scale, cur_scales_ptr, 8);
                vector_fp4x2_e2m1_t packed;
                // UNPACK4 keeps each low/high nibble pair together: one conversion yields 128 ordered BF16 values.
                asc_loadalign_unpack4_postupdate(
                    packed,
                    cur_payload_ptr,
                    64 + (chunk+1 == D_QK/NUM_BF16_IN_VEC ? FP4_UB_TOKEN_BYTES - FP4Format::QUANT_BYTES : 0)
                );
                asc_e2m1x22bfloat16(values, packed, full_mask, ASC_DISPERSE_FIRST_QUARTER);
                asc_mul(values, values, scale, full_mask);
                vsstb(values, cur_dst_ptr, config.config, full_mask, POST_UPDATE);
            }

            vector_bf16 tmp;
            asc_storealign_postupdate(cur_dst_ptr, tmp, -(D_QK/NUM_BF16_IN_VEC)*(B_TOPK_PER_V+1)*256/sizeof(bf16) + FRACTAL_W, none_mask);  // Use this to update `cur_dst_ptr`
        }
    } else {
        static_assert(D_QK == 512 && SCALE_GRAN == 32);
        auto full_mask = asc_create_mask_b8(PAT_ALL);
        auto none_mask = asc_create_mask_b16(PAT_ALLF);

        // Gather eight inline scale rows at once, then convert UE8M0 to BF16.
        // Index i selects row i/16, scale i%16; raw records remain read-only.
        vector_uint16_t scale_indices, row_indices;
        asc_arange((vector_int16_t&)scale_indices, int16_t(0));
        asc_shiftright_scalar(row_indices, scale_indices, 4, full_mask);
        asc_mul_scalar(row_indices, row_indices, FP8_UB_TOKEN_BYTES - NUM_SCALES_PER_TOKEN, full_mask);
        asc_add(scale_indices, row_indices, scale_indices, full_mask);
        __ubuf__ uint8_t* raw_scales = (__ubuf__ uint8_t*)ub_buf.gathered_kv[kv_buf_idx][0] + FP8Format::QUANT_BYTES;
        __ubuf__ uint16_t* dst_scales = (__ubuf__ uint16_t*)ub_buf.vf_scratchpad;
        #pragma unroll 1
        for (uint16_t row = 0; row < B_TOPK_PER_V; row += 8) {
            vector_uint16_t scales_bf16;
            asc_gather(scales_bf16, raw_scales, scale_indices, full_mask);
            raw_scales += 8 * FP8_UB_TOKEN_BYTES;
            // Preserve the existing clamp for invalid/NaN scale encodings.
            asc_min_scalar(scales_bf16, scales_bf16, 0xE0, full_mask);
            asc_shiftleft_scalar(scales_bf16, scales_bf16, 7, full_mask);
            asc_storealign_postupdate(dst_scales, scales_bf16, NUM_BF16_IN_VEC, full_mask);
        }

        // Now scales are converted to BF16
        asc_mem_bar(VST_VLD);
        asc_store_align_config_post config;
        config.block_stride = B_TOPK_PER_V+1;
        config.repeat_stride = (B_TOPK_PER_V+1) * (256/32);

        __ubuf__ gathered_kv_t* cur_gathered_kv_ptr = ub_buf.gathered_kv[kv_buf_idx][0];
        __ubuf__ bf16* cur_gathered_scale_factors_ptr = (__ubuf__ bf16*)ub_buf.vf_scratchpad;
        __ubuf__ bf16* cur_dst_ptr = ub_buf.gathered_kv_in_nz;

        #pragma unroll 1
        for (uint16_t i = 0; i < B_TOPK_PER_V; ++i) {
            vector_bf16 scale_factors[4];
            asc_loadalign_brc_elem2datablock_postupdate(scale_factors[0], cur_gathered_scale_factors_ptr, 8);        // s0x16, s1x16, s2x16, ..., s7x16
            asc_loadalign_brc_elem2datablock_postupdate(scale_factors[2], cur_gathered_scale_factors_ptr, 8);    // s8x16, s9x16, s10x16, ..., s15x16
            asc_intlv(scale_factors[0], scale_factors[1], scale_factors[0], scale_factors[0]);  // scale_factors[0]: s0x32, s1x32, s2x32, s3x32; scale_factors[1]: s4x32, s5x32, s6x32, s7x32
            asc_intlv(scale_factors[2], scale_factors[3], scale_factors[2], scale_factors[2]);

            // Finite FP8 values are exactly representable in BF16; their FP32 low halves are zero.
            #pragma unroll
            for (uint16_t chunk_idx = 0; chunk_idx < D_QK / NUM_BF16_IN_VEC; ++chunk_idx) {
                vector_fp8_e4m3fn_t data_fp8;   // 0 x 1 x 2 x 3 x ...
                asc_loadalign_unpack_postupdate(
                    data_fp8,
                    cur_gathered_kv_ptr,
                    128 + (chunk_idx+1 == D_QK / NUM_BF16_IN_VEC ? FP8_UB_TOKEN_BYTES - FP8Format::QUANT_BYTES : 0)
                );
                vector_float data_fp32_even, data_fp32_odd;
                asc_e4m32float(data_fp32_even, data_fp8, full_mask);
                asc_e4m32float_v3(data_fp32_odd, data_fp8, full_mask);
                vector_bf16 data_bf16;
                vector_uint32_t even_bf16_bits;
                asc_shiftright_scalar(even_bf16_bits, (vector_uint32_t&)data_fp32_even, 16, full_mask);
                // Valid KV payloads are finite; masked gathers duplicate a valid token or retain zero/finite data.
                asc_or((vector_uint32_t&)data_bf16, even_bf16_bits, (vector_uint32_t&)data_fp32_odd, full_mask);
                asc_mul(data_bf16, data_bf16, scale_factors[chunk_idx], full_mask);
                vsstb(
                    data_bf16,
                    cur_dst_ptr,
                    config.config,
                    full_mask,
                    POST_UPDATE
                );
            }

            vector_bf16 tmp;
            asc_storealign_postupdate(cur_dst_ptr, tmp, -(D_QK/NUM_BF16_IN_VEC)*(B_TOPK_PER_V+1)*256/sizeof(bf16) + FRACTAL_W, none_mask);  // Use this to update `cur_dst_ptr`
        }
    }
}

template<bool IS_DECODE, bool SWA>
template<bool IS_BLOCK0>
__simd_vf__ void Kernel<IS_DECODE,SWA>::softmax_vf(__ubuf__ UnifiedBufferMemoryPlan& ub_buf, float sm_scale, uint32_t job_idx, uint32_t kv_block_idx, uint32_t index_buf_idx, uint32_t ub_indices_arr_offset, uint32_t s_kv, uint32_t subblock_idx, bool check_partial_tile) {
    // p and s are laid out in NZ
    auto full_mask = asc_create_mask_b16(PAT_ALL);
    auto vl8_mask = asc_create_mask_b32(PAT_VL8);

    /*
    Every `asc_loadalign_deintlv_postupdate` below reads 8 rows x 16 columns of P (2 UB vectors) at once and
    de-interleaves them into 8 rows x 8 even columns + 8 rows x 8 odd columns. The register layout is
    therefore [row][pair], where a `pair` is a pair of adjacent KV tokens (`2 * pair` and `2 * pair + 1`).

    The column-valid masks are derived from `smaller_indices` / `larger_indices`: `asc_loadalign_brc_datablock`
    repeats the 8 (pair) elements of a 16-column group 8 times, which matches the [row][pair] layout exactly.
    They only depend on the column group, so both loops that consume P iterate the column groups in the outer
    loop and compute the two masks once per group; each pair dies at the end of its group instead of staying
    alive per row group (2 masks * 4 groups would overflow the 8 predicate registers).
    */
    static_assert(MMA_M_PER_V % 8 == 0);
    static_assert(B_TOPK % FRACTAL_W == 0);
    static constexpr uint32_t NUM_ROW_GROUPS = MMA_M_PER_V / 8;
    static constexpr uint32_t NUM_COL_GROUPS = B_TOPK / FRACTAL_W;

    __ubuf__ uint32_t* cur_smaller_indices_ptr = ub_buf.smaller_indices[index_buf_idx] + ub_indices_arr_offset;
    __ubuf__ uint32_t* cur_larger_indices_ptr = ub_buf.larger_indices[index_buf_idx] + ub_indices_arr_offset;

    __ubuf__ float* cur_row_max_ptr = ub_buf.row_max[job_idx&1];

    // Merge the row max of this KV block with the row max of the previous KV blocks
    vector_float cur_rows_max[NUM_ROW_GROUPS];
    #pragma unroll
    for (uint32_t rg = 0; rg < NUM_ROW_GROUPS; ++rg) {
        if constexpr (IS_BLOCK0) {
            asc_duplicate_scalar(cur_rows_max[rg], std::numeric_limits<float>::lowest());
        } else {
            asc_loadalign_brc_elem2datablock(cur_rows_max[rg], ub_buf.row_max[job_idx&1], rg*8);
        }
    }

    // Iterate the column groups in the outer loop so that the two column-valid masks of a group are computed only once per group.
    // Every chunk of P is visited exactly once and in ascending address order (chunk (col_group, rg) resides at 128 * (4 * col_group + rg))
    #pragma unroll
    for (uint32_t col_group = 0; col_group < NUM_COL_GROUPS; ++col_group) {
        __ubuf__ float* cur_p_ptr = ub_buf.p + 2*NUM_FLOAT_IN_VEC*NUM_ROW_GROUPS*col_group;
        vector_bool col_valid_even, col_valid_odd;
        {
            vector_uint32_t smaller_indices, larger_indices;
            asc_loadalign_brc_datablock(smaller_indices, cur_smaller_indices_ptr, col_group*8);
            asc_loadalign_brc_datablock(larger_indices, cur_larger_indices_ptr, col_group*8);
            // For each pair of indices, there are three cases:
            //  1) Both indices are valid. Token with smaller index will be placed at position 0 and token with larger index will be placed at position 1
            //  2) One index is valid and the other one is invalid. The valid token will be placed at position 0
            //  3) Both indices are invalid
            // In any case above, we can use `smaller_indices` and `larger_indices` to distinguish which token is valid and which one is invalid
            asc_lt_scalar(col_valid_even, smaller_indices, s_kv, full_mask);
            asc_lt_scalar(col_valid_odd, larger_indices, s_kv, full_mask);
        }
        #pragma unroll
        for (uint32_t rg = 0; rg < NUM_ROW_GROUPS; ++rg) {
            vector_float p_even, p_odd;
            asc_loadalign_deintlv(p_even, p_odd, cur_p_ptr, 2*NUM_FLOAT_IN_VEC*rg);
            // vmax with MODE_MERGING retains the original value of `dst` if one position is being masked-off
            vmax(cur_rows_max[rg], cur_rows_max[rg], p_even, col_valid_even, MODE_MERGING);
            vmax(cur_rows_max[rg], cur_rows_max[rg], p_odd, col_valid_odd, MODE_MERGING);
        }
    }

    #pragma unroll
    for (uint32_t rg = 0; rg < NUM_ROW_GROUPS; ++rg) {
        asc_reduce_max_datablock(cur_rows_max[rg], cur_rows_max[rg], full_mask);
        asc_storealign(cur_row_max_ptr, cur_rows_max[rg], rg*8, vl8_mask);
    }

    asc_mem_bar(VST_VLD);

    if constexpr (not IS_BLOCK0) {
        [[maybe_unused]] vector_float sm_scale_div_rms;

        vector_float new_rows_max, old_row_max_for_o;
        asc_loadalign(new_rows_max, ub_buf.row_max[job_idx&1]);
        asc_loadalign(old_row_max_for_o, ub_buf.row_max_for_o[job_idx&1]);
        vector_float row_max_max_delta;
        asc_sub(row_max_max_delta, new_rows_max, old_row_max_for_o, full_mask);

        {
            asc_mul_scalar(row_max_max_delta, row_max_max_delta, sm_scale, full_mask);
        }
        // Create a mask whose first "num valid heads in this subblock" lanes are set to 1
        vector_bool valid_rows_mask_for_row_max;
        if constexpr (H_Q_PER_AI_CORE == 64) {
            // MMA_M is 64. Each AIV is responsible for 32 heads, occupying the first 32 lanes in SIMD reg
            valid_rows_mask_for_row_max = asc_create_mask_b32(PAT_VL32);
        } else if constexpr (H_Q_PER_AI_CORE == 32) {
            // MMA_M is 32. Each AIV is responsible for 16 heads, occupying the first 16 lanes in SIMD reg
            valid_rows_mask_for_row_max = asc_create_mask_b32(PAT_VL16);
        } else {
            uint32_t my_subblock_start_head_idx = subblock_idx * MMA_M_PER_V;
            uint32_t num_valid_heads = H_Q_PER_AI_CORE >= my_subblock_start_head_idx ? H_Q_PER_AI_CORE - my_subblock_start_head_idx : 0u;
            num_valid_heads = min(num_valid_heads, MMA_M_PER_V);
            vector_int32_t arange_vec;
            asc_arange(arange_vec, 0);
            asc_lt_scalar(valid_rows_mask_for_row_max, arange_vec, num_valid_heads, full_mask);
        }
        asc_reduce_max(row_max_max_delta, row_max_max_delta, valid_rows_mask_for_row_max);
        asc_duplicate(row_max_max_delta, row_max_max_delta, full_mask);    // The maximum of {new_rows_max[i] - old_row_max_for_o[i] | i = 0...MMA_M_PER_V-1} is broadcasted to every number in `row_max_max_delta`

        vector_bool should_rescale;
        // Sparse prefixes are sensitive to BF16 probability rounding at the source
        // boundary. For a partial first compressed tile, adopt an increased maximum
        // immediately. Dense tiles retain FlashMLA's deferred rescale policy.
        asc_gt_scalar(should_rescale, row_max_max_delta, RESCALE_THRESHOLD, full_mask);
        if (!SWA && check_partial_tile) {
            vector_uint32_t larger, largest;
            asc_loadalign(larger, cur_larger_indices_ptr);
            asc_reduce_max(largest, larger, asc_create_mask_b32(PAT_VL32));
            asc_duplicate(largest, largest, full_mask);
            vector_bool partial;
            asc_ge_scalar(partial, largest, s_kv, full_mask);
            vector_float zero, threshold;
            asc_duplicate_scalar(zero, 0.f);
            asc_duplicate_scalar(threshold, float(RESCALE_THRESHOLD));
            asc_select(threshold, zero, threshold, partial);
            asc_gt(should_rescale, row_max_max_delta, threshold, full_mask);
        }
        vector_float new_row_max_for_o;
        asc_select(new_row_max_for_o, new_rows_max, old_row_max_for_o, should_rescale);
        asc_storealign(ub_buf.row_max_for_o[job_idx&1], new_row_max_for_o, full_mask);

        vector_float row_rescale_factor;
        vector_float old_new_row_max_for_o_diff;    // old_row_max_for_o - new_row_max_for_o
        asc_sub(old_new_row_max_for_o_diff, old_row_max_for_o, new_row_max_for_o, full_mask);
        {
            asc_mul_scalar(row_rescale_factor, old_new_row_max_for_o_diff, sm_scale, full_mask);
        }
        asc_exp(row_rescale_factor, row_rescale_factor, full_mask);
        asc_storealign(ub_buf.row_rescale_factor[job_idx&1][kv_block_idx&1], row_rescale_factor, full_mask);

        asc_mem_bar(VST_VLD);

        // The scalar vote must use the same predicate as the vector update.
        vector_float no_vote, vote;
        asc_duplicate_scalar(no_vote, 0.f);
        asc_select(vote, row_max_max_delta, no_vote, should_rescale);
        asc_storealign_1st(&(ub_buf.row_max_max_delta[job_idx&1][kv_block_idx&1]), vote);
    } else {
        vector_float row_max;
        asc_loadalign(row_max, ub_buf.row_max[job_idx&1]);
        asc_storealign(ub_buf.row_max_for_o[job_idx&1], row_max, full_mask);
        asc_mem_bar(VST_VLD);
    }

    __ubuf__ float* cur_row_sum_ptr = ub_buf.row_sum[job_idx&1];
    __ubuf__ float* cur_row_max_for_o_ptr = ub_buf.row_max_for_o[job_idx&1];
    __ubuf__ float* cur_row_sum_rescale_ptr = ub_buf.row_rescale_factor[job_idx&1][kv_block_idx&1];
    [[maybe_unused]] __ubuf__ float* cur_sm_scale_div_rms_ptr = ub_buf.sm_scale_div_rms[job_idx % NUM_SM_SCALE_DIV_RMS_BUFS];
    static constexpr uint32_t S_GROUP_STRIDE = 2*MMA_M_PER_V*FRACTAL_W;
    __ubuf__ bf16* cur_s_base_ptr = (__ubuf__ bf16*)ub_buf.p;
    // The per-row values (row max for O, old row sum) are the same for all column groups, and the column-valid
    // masks only depend on the column group. So instead of `rg` outer / `col_group` inner we iterate
    // `col_group` outer / `rg` inner: each pair of column-valid masks is then computed once per column group
    // instead of once per (row group, column group). The per-row values therefore have to stay live in
    // registers across the column groups, and the inner `rg` loop must be fully unrolled because the arrays
    // can only be indexed by a compile-time constant.
    vector_float cur_rows_max_for_o[NUM_ROW_GROUPS];
    vector_float cur_rows_sum[NUM_ROW_GROUPS];
    [[maybe_unused]] vector_float cur_sm_scale_div_rms[NUM_ROW_GROUPS];
    #pragma unroll
    for (uint32_t rg = 0; rg < NUM_ROW_GROUPS; ++rg) {
        uint32_t start_row = rg * 8;

        // All per-row values hold one float per head: element-to-datablock gives the 8 rows x 8 lanes layout of P directly
        asc_loadalign_brc_elem2datablock(cur_rows_max_for_o[rg], cur_row_max_for_o_ptr, start_row);
        {
            asc_mul_scalar(cur_rows_max_for_o[rg], cur_rows_max_for_o[rg], sm_scale, full_mask);
        }

        if constexpr (IS_BLOCK0) {
            asc_duplicate_scalar(cur_rows_sum[rg], 0);
        } else {
            asc_loadalign(cur_rows_sum[rg], cur_row_sum_ptr, rg*NUM_FLOAT_IN_VEC);
            vector_float row_sum_rescale;
            asc_loadalign_brc_elem2datablock(row_sum_rescale, cur_row_sum_rescale_ptr, start_row);
            asc_mul(cur_rows_sum[rg], cur_rows_sum[rg], row_sum_rescale, full_mask);
        }
    }

    #pragma unroll 1    // Don't unroll to reduce code size, which prevents VF's ICache miss
    for (uint32_t col_group = 0; col_group < NUM_COL_GROUPS; ++col_group) {
        vector_bool col_valid_even, col_valid_odd;
        {
            vector_uint32_t smaller_indices, larger_indices;
            asc_loadalign_brc_datablock(smaller_indices, cur_smaller_indices_ptr, col_group*8);
            asc_loadalign_brc_datablock(larger_indices, cur_larger_indices_ptr, col_group*8);
            asc_lt_scalar(col_valid_even, smaller_indices, s_kv, full_mask);
            asc_lt_scalar(col_valid_odd, larger_indices, s_kv, full_mask);
        }

        __ubuf__ float* cur_p_col_ptr = ub_buf.p + col_group*(MMA_M_PER_V*FRACTAL_W);
        __ubuf__ bf16* cur_s_col_ptr = cur_s_base_ptr + col_group*S_GROUP_STRIDE;
        #pragma unroll
        for (uint32_t rg = 0; rg < NUM_ROW_GROUPS; ++rg) {
            uint32_t start_row = rg * 8;

            __ubuf__ float* cur_p_chunk_ptr = cur_p_col_ptr + start_row*FRACTAL_W;
            __ubuf__ float* cur_p_load_ptr = cur_p_chunk_ptr;
            vector_float p_even, p_odd;
            asc_loadalign_deintlv_postupdate(p_even, p_odd, cur_p_load_ptr, 2*NUM_FLOAT_IN_VEC);
            {
                asc_mul_scalar(p_even, p_even, sm_scale, full_mask);
                asc_mul_scalar(p_odd, p_odd, sm_scale, full_mask);
            }

            vector_float p_exp_even, p_exp_odd;
            asc_exp_sub(p_exp_even, p_even, cur_rows_max_for_o[rg], col_valid_even);
            asc_exp_sub(p_exp_odd, p_odd, cur_rows_max_for_o[rg], col_valid_odd);
            // Add the two tokens of every pair first, so swapping the two tokens of a pair does not change `row_sum`
            vector_float pair_sum;
            asc_add(pair_sum, p_exp_even, p_exp_odd, full_mask);
            asc_add(cur_rows_sum[rg], cur_rows_sum[rg], pair_sum, full_mask);

            vector_bf16 s_even, s_odd, s_bf16;
            asc_float2bfloat16_rn(s_even, p_exp_even, full_mask);
            asc_float2bfloat16_rn_v2(s_odd, p_exp_odd, full_mask);
            asc_or((vector_uint16_t&)s_bf16, (vector_uint16_t&)s_even, (vector_uint16_t&)s_odd, full_mask);
            asc_storealign(cur_s_col_ptr + start_row*FRACTAL_W, s_bf16, full_mask);
        }
    }

    #pragma unroll
    for (uint32_t rg = 0; rg < NUM_ROW_GROUPS; ++rg) {
        asc_storealign(cur_row_sum_ptr, cur_rows_sum[rg], rg*NUM_FLOAT_IN_VEC, full_mask);
    }
}

/*
output_accum := (cur_output_frag [+ output_accum]) * row_rescale_factor
*/
template<bool IS_DECODE, bool SWA>
template<bool PERFORM_ADD>
__simd_vf__ void Kernel<IS_DECODE,SWA>::add_and_scale_o_vf(__ubuf__ UnifiedBufferMemoryPlan& ub_buf, uint32_t output_frag_idx, uint32_t cur_o_frag_buf_idx, float sm_scale, uint32_t job_idx, uint32_t kv_block_idx) {
    auto full_mask = asc_create_mask_b32(PAT_ALL);
    // `output_accum` holds one [MMA_M_PER_V][OUTPUT_FRAG_D_VO] block per fragment, so this fragment's rows
    // are contiguous (row stride = OUTPUT_FRAG_D_VO floats).
    __ubuf__ float* cur_output_accum_ptr = ub_buf.output_accum[output_frag_idx];
    __ubuf__ float* cur_cur_output_frag_ptr = ub_buf.cur_output_frag[cur_o_frag_buf_idx][0];

    #pragma unroll 1
    for (uint16_t row = 0; row < MMA_M_PER_V; row += 1) {
        vector_float cur_scale;
        asc_loadalign_brc(cur_scale, ub_buf.row_rescale_factor[job_idx&1][kv_block_idx&1], row);

        static constexpr uint32_t NUM_FLOAT_IN_VEC = 256 / sizeof(float);
        #pragma unroll
        for (uint16_t col = 0; col < OUTPUT_FRAG_D_VO / NUM_FLOAT_IN_VEC; ++col) {
            uint32_t cur_offset = row * (uint32_t)OUTPUT_FRAG_D_VO + col * NUM_FLOAT_IN_VEC;
            vector_float new_output;
            asc_loadalign(new_output, cur_cur_output_frag_ptr, cur_offset);
            if constexpr (PERFORM_ADD) {
                vector_float old_output;
                asc_loadalign(old_output, cur_output_accum_ptr, cur_offset);
                asc_add(new_output, old_output, new_output, full_mask);
            }
            asc_mul(new_output, new_output, cur_scale, full_mask);
            asc_storealign(cur_output_accum_ptr, new_output, cur_offset, full_mask);
        }
    }
}

template<bool IS_DECODE, bool SWA>
__simd_vf__ void Kernel<IS_DECODE,SWA>::get_final_lse_and_denorm_vf(__ubuf__ UnifiedBufferMemoryPlan& ub_buf, uint32_t job_idx, float sm_scale) {
    auto full_mask = asc_create_mask_b32(PAT_ALL);
    auto b32_vl8_mask = asc_create_mask_b32(PAT_VL8);
    // Only the first MMA_M_PER_V lanes hold one value per head
    static_assert(MMA_M_PER_V == 32);
    auto row_lane_mask = asc_create_mask_b32(PAT_VL32);

    __ubuf__ float* cur_row_sum_ptr = ub_buf.row_sum[job_idx&1];
    __ubuf__ float* cur_row_sum_write_back_ptr = ub_buf.row_sum[job_idx&1];
    static_assert(MMA_M_PER_V % 8 == 0);
    #pragma unroll 1
    for (uint32_t i = 0; i < MMA_M_PER_V/8; i += 1) {
        vector_float row_sum;
        asc_loadalign(row_sum, cur_row_sum_ptr, i*NUM_FLOAT_IN_VEC);
        asc_reduce_sum_datablock(row_sum, row_sum, full_mask);
        asc_storealign_postupdate(cur_row_sum_write_back_ptr, row_sum, 8, b32_vl8_mask);
    }

    vector_float row_max, row_max_for_o;
    asc_loadalign(row_max, ub_buf.row_max[job_idx&1]);
    asc_loadalign(row_max_for_o, ub_buf.row_max_for_o[job_idx&1]);

    vector_bool is_row_all_masked;
    asc_eq_scalar(is_row_all_masked, row_max, std::numeric_limits<float>::lowest(), row_lane_mask);

    {
        asc_mul_scalar(row_max, row_max, sm_scale, full_mask);
        asc_mul_scalar(row_max_for_o, row_max_for_o, sm_scale, full_mask);
    }

    vector_float row_sum;
    asc_mem_bar(VST_VLD);   // Defer the loading of row_sum until now to workaround the overhead of the mem bar
    asc_loadalign(row_sum, ub_buf.row_sum[job_idx&1]);

    vdup(row_max, -std::numeric_limits<float>::infinity(),is_row_all_masked, MODE_MERGING);
    asc_storealign(ub_buf.row_max[job_idx&1], row_max, full_mask);

    vector_float lse;
    asc_ln(lse, row_sum, full_mask);
    asc_add(lse, lse, row_max_for_o, full_mask);
    vdup(lse, +std::numeric_limits<float>::infinity(),is_row_all_masked, MODE_MERGING);
    asc_storealign(ub_buf.row_sum[job_idx&1], lse, full_mask);

    vector_float row_sum_for_denorm = row_sum;
    if constexpr (HAVE_ATTN_SINK) {
        vector_float attn_sink;
        asc_loadalign(attn_sink, ub_buf.attn_sink);
        asc_exp_sub(attn_sink, attn_sink, row_max_for_o, full_mask);
        asc_add(row_sum_for_denorm, row_sum_for_denorm, attn_sink, full_mask);
    }
    vector_float denorm;
    asc_duplicate_scalar(denorm, 1.0f);
    asc_div(denorm, denorm, row_sum_for_denorm, full_mask);
    vdup(denorm, 0, is_row_all_masked, MODE_MERGING);

    {
        asc_storealign(ub_buf.row_denorm[job_idx % NUM_ROW_DENORM_BUFS], denorm, full_mask);
        if constexpr (SWA) {
            vector_float d0, d1, d2;
            asc_intlv(d0, d2, denorm, denorm);
            asc_intlv(d0, d1, d0, d0);
            asc_storealign(ub_buf.row_denorm[job_idx%NUM_ROW_DENORM_BUFS], d0, 64, full_mask);
            asc_storealign(ub_buf.row_denorm[job_idx%NUM_ROW_DENORM_BUFS], d1, 128, full_mask);
        }
    }
}

template<bool IS_DECODE,bool SWA>
template<bool HAVE_PREVIOUS_OUTPUT_ACCUM>
__simd_vf__ void Kernel<IS_DECODE,SWA>::output_stage0(__ubuf__ UnifiedBufferMemoryPlan& ub_buf, uint32_t output_frag_idx, uint32_t cur_o_frag_buf_idx, uint32_t job_idx) {
    static_assert(OUTPUT_FRAG_D_VO == 128 && SCALE_GRAN == 32);

    auto full_mask = asc_create_mask_b8(PAT_ALL);
    auto b32_vl8_mask = asc_create_mask_b32(PAT_VL8);

    __ubuf__ float* cur_cur_output_frag_ptr = ub_buf.cur_output_frag[cur_o_frag_buf_idx][0];
    __ubuf__ float* cur_output_accum_ptr = ub_buf.output_accum[output_frag_idx];
    __ubuf__ float* cur_block_max_ptr = ub_buf.o_block_max + output_frag_idx * (MMA_M_PER_V * OUTPUT_FRAG_D_VO / SCALE_GRAN * 4);
    #pragma unroll 1
    for (uint32_t row = 0; row < MMA_M_PER_V; row += 1) {
        #pragma unroll
        for (uint32_t j = 0; j < OUTPUT_FRAG_D_VO / NUM_FLOAT_IN_VEC; ++j) {
            vector_float input;
            if constexpr (HAVE_PREVIOUS_OUTPUT_ACCUM) {
                vector_float t;
                asc_loadalign(input, cur_output_accum_ptr);
                asc_loadalign_postupdate(t, cur_cur_output_frag_ptr, NUM_FLOAT_IN_VEC);
                asc_add(input, input, t, full_mask);
                asc_storealign_postupdate(cur_output_accum_ptr, input, NUM_FLOAT_IN_VEC, full_mask);
            } else {
                // no previous accumulator: the CUBE Core has already written the O into `output_accum`
                asc_loadalign_postupdate(input, cur_output_accum_ptr, NUM_FLOAT_IN_VEC);
            }
            asc_abs(input, input, full_mask);
            asc_reduce_max_datablock((vector_uint32_t&)input, (vector_uint32_t&)input, full_mask);
            asc_storealign_postupdate(cur_block_max_ptr, input, 8, b32_vl8_mask);
        }
    }
}

/*
Subroutine for the fused mode (HAVE_Q_O_ROPE_AND_O_CAST = true)'s partial O copy out stage 1
Similar to stage0, but performs RoPE, and reduce among every 2 numbers in `ub.o_block_max`
*/
template<bool IS_DECODE,bool SWA>
template<bool HAVE_PREVIOUS_OUTPUT_ACCUM>
__simd_vf__ void Kernel<IS_DECODE,SWA>::output_stage1(__ubuf__ UnifiedBufferMemoryPlan& ub_buf, uint32_t job_idx, uint32_t rope_cos_sin_buf_idx) {
    auto full_mask = asc_create_mask_b8(PAT_ALL);
    auto b32_vl8_mask = asc_create_mask_b32(PAT_VL8);   // 8 x b32 = 32 B = the 8 live maxima lanes

    vector_float rope_a, rope_b;    // [cos0, sin0, cos1, sin1, ...], [-sin0, cos0, -sin1, cos1, ...]
    {
        vector_float rope_cos, rope_sin, neg_sin, tmp;
        asc_loadalign(rope_cos, ub_buf.angles[rope_cos_sin_buf_idx]);
        asc_loadalign(rope_sin, ub_buf.angles[rope_cos_sin_buf_idx], D_ROPE/2);
        asc_neg(neg_sin, rope_sin, full_mask);
        asc_intlv(rope_a, tmp, rope_cos, rope_sin);
        asc_intlv(rope_b, tmp, neg_sin, rope_cos);
    }

    // Get the maximum of each 8 numbers for the last output fragment
    __ubuf__ float* cur_cur_output_frag_ptr = ub_buf.cur_output_frag[(NUM_OUTPUT_FRAGS-1)%NUM_OUTPUT_FRAG_BUFS][0];
    __ubuf__ float* cur_output_accum_ptr = ub_buf.output_accum[NUM_OUTPUT_FRAGS-1];
    __ubuf__ float* cur_block_max_ptr = ub_buf.o_block_max + (NUM_OUTPUT_FRAGS-1) * (MMA_M_PER_V * OUTPUT_FRAG_D_VO / SCALE_GRAN * 4);
    #pragma unroll 1
    for (uint32_t row = 0; row < MMA_M_PER_V; row += 1) {
        #pragma unroll
        for (uint32_t j = 0; j < OUTPUT_FRAG_D_VO / NUM_FLOAT_IN_VEC; ++j) {
            vector_float input;
            asc_loadalign(input, cur_output_accum_ptr);
            if constexpr (HAVE_PREVIOUS_OUTPUT_ACCUM) {
                vector_float t;
                asc_loadalign_postupdate(t, cur_cur_output_frag_ptr, NUM_FLOAT_IN_VEC);
                asc_add(input, input, t, full_mask);
            }
            vector_float denorm;
            asc_loadalign_brc(denorm, ub_buf.row_denorm[job_idx % NUM_ROW_DENORM_BUFS], row);
            asc_mul(input, input, denorm, full_mask);
            vector_bf16 rounded;
            vcvt(rounded, input, full_mask, ROUND_R, RS_DISABLE, PART_ODD, MODE_ZEROING);
            input = (vector_float&)rounded;

            // RoPE
            if (j == OUTPUT_FRAG_D_VO / NUM_FLOAT_IN_VEC - 1) {
                vector_float x0, x1;
                asc_mul(x0, input, rope_a, full_mask);
                asc_mul(x1, input, rope_b, full_mask);
                asc_pair_reduce_sum(x0, x0, full_mask);
                asc_pair_reduce_sum(x1, x1, full_mask);
                asc_intlv(input, x0, x0, x1);
                vcvt(rounded, input, full_mask, ROUND_R, RS_DISABLE, PART_ODD, MODE_ZEROING);
                input = (vector_float&)rounded;
            }

            asc_storealign_postupdate(cur_output_accum_ptr, input, NUM_FLOAT_IN_VEC, full_mask);
            asc_abs(input, input, full_mask);
            asc_reduce_max_datablock((vector_uint32_t&)input, (vector_uint32_t&)input, full_mask);
            asc_storealign_postupdate(cur_block_max_ptr, input, 8, b32_vl8_mask);
        }
    }
    asc_mem_bar(VST_VLD);

    // Reduce-max every 2 adjacent numbers in `ub_buf.o_block_max`
    // i.e. every 2 adjacent 8-element datablocks -> one 16-dim maximum per lane.
    cur_block_max_ptr = ub_buf.o_block_max;
    __ubuf__ float* cur_block_max_ptr2 = ub_buf.o_block_max;
    #pragma unroll 1
    for (uint32_t i = 0; i < MMA_M_PER_V * (D_VO / SCALE_GRAN) * 4 / NUM_FLOAT_IN_VEC / 2; i += 1) {
        vector_float block_max, block_max0, block_max1;
        asc_loadalign_deintlv_postupdate(block_max0, block_max1, cur_block_max_ptr, 2*NUM_FLOAT_IN_VEC);
        asc_max(block_max, block_max0, block_max1, full_mask);
        asc_storealign_postupdate(cur_block_max_ptr2, block_max, NUM_FLOAT_IN_VEC, full_mask);
    }
}

/*
Subroutine for the fused mode (HAVE_Q_O_ROPE_AND_O_CAST = true)'s partial O copy out stage 2
- Process those amax (absolute of maximum), get scale and scale inv; the multipliers are staged over the amax data
- cast-to-fp8
*/
template<bool IS_DECODE,bool SWA>
__simd_vf__ void Kernel<IS_DECODE,SWA>::prefill_stage2(__ubuf__ UnifiedBufferMemoryPlan& ub_buf, uint32_t job_idx) {
    __ubuf__ float* cur_block_max_ptr = ub_buf.o_block_max;
    auto full_mask = asc_create_mask_b8(PAT_ALL);
    vector_uint32_t full_254_vector;
    asc_duplicate_scalar(full_254_vector, 254);

    // Get the scale and scale_inv for each quantization chunk (i.e. 32 elements)
    cur_block_max_ptr = ub_buf.o_block_max;
    __ubuf__ uint8_t* cur_o_scale_factors_ptr = ub_buf.o_scale_factors;
    __ubuf__ float* cur_denorm_ptr = ub_buf.row_denorm[job_idx % NUM_ROW_DENORM_BUFS];
    #pragma unroll 1
    for (uint32_t o_frag_idx = 0; o_frag_idx < NUM_OUTPUT_FRAGS; ++o_frag_idx) {
        static constexpr uint32_t NUM_ITERS_PER_O_FRAG = constexpr_max(MMA_M_PER_V * (OUTPUT_FRAG_D_VO / SCALE_GRAN) / NUM_FLOAT_IN_VEC, 1);
        #pragma unroll
        for (uint32_t i = 0; i < NUM_ITERS_PER_O_FRAG; i += 1) {
            bool is_last_i_in_o_frag = i+1 == NUM_ITERS_PER_O_FRAG;
            vector_float block_max, block_max0, block_max1;
            asc_loadalign_deintlv_postupdate(block_max0, block_max1, cur_block_max_ptr, 2*NUM_FLOAT_IN_VEC);
            asc_max(block_max, block_max0, block_max1, full_mask);

            vector_float denorm0, denorm1, denorm, one;
            // Four copies per logical head, generated when finalizing softmax.
            asc_loadalign(denorm, ub_buf.row_denorm[job_idx%NUM_ROW_DENORM_BUFS], 64 + i * NUM_FLOAT_IN_VEC);
            if (o_frag_idx == NUM_OUTPUT_FRAGS-1) {
                asc_duplicate_scalar(denorm, 1.f);
            } else {
                asc_mul(block_max, block_max, denorm, full_mask);
                vector_bf16 rb;
                vcvt(rb, block_max, full_mask, ROUND_R, RS_DISABLE, PART_ODD, MODE_ZEROING);
                block_max = (vector_float&)rb;
            }
            vector_uint32_t exponent;
            asc_shiftright_scalar(exponent, (vector_uint32_t&)block_max, 23, full_mask);
            asc_add_scalar((vector_int32_t&)exponent, (vector_int32_t&)exponent, -8, full_mask);
            asc_max_scalar((vector_int32_t&)exponent, (vector_int32_t&)exponent, 0, full_mask);
            asc_storealign_pack_quarter_postupdate(
                (__ubuf__ uint32_t *&)cur_o_scale_factors_ptr,
                exponent,
                NUM_FLOAT_IN_VEC / 4,   // /4 since the unit of the offset is `sizeof(uint32_t)`
                full_mask
            );

            vector_uint32_t exponent_inv;
            vector_float chunk_mult, tmp;
            asc_sub(exponent_inv, full_254_vector, exponent, full_mask);
            asc_shiftleft_scalar(exponent_inv, exponent_inv, 23, full_mask);
            vector_bool zero;
            asc_eq_scalar(zero, exponent, 0u, full_mask);
            vector_float zeros;
            asc_duplicate_scalar(zeros, 0.f);
            asc_select(chunk_mult, zeros, (vector_float&)exponent_inv, zero);
            asc_mul(chunk_mult, chunk_mult, denorm, full_mask);

            // Interleave so that each scale appears in `block_max` for two times
            // Since CANN does not provide `asc_storealign_intlv_postupdate`, we `postupdate` the `cur_block_max_ptr` by `asc_loadalign_deintlv_postupdate` and give a `-2 * NUM_FLOAT_IN_VEC` offset here
            asc_storealign_intlv((__ubuf__ uint32_t*&)cur_block_max_ptr, (vector_uint32_t&)chunk_mult,
                                 (vector_uint32_t&)chunk_mult, -2 * NUM_FLOAT_IN_VEC);
        }
    }
    asc_mem_bar(VST_VLD);

    __ubuf__ float* cur_output_accum_ptr = ub_buf.output_accum[0];
    cur_block_max_ptr = ub_buf.o_block_max;
    __ubuf__ uint32_t* fp8_ptr = (__ubuf__ uint32_t*)(ub_buf.output_accum[0]);
    #pragma unroll 1
    for (uint32_t row = 0; row < MMA_M_PER_V * (D_VO / OUTPUT_FRAG_D_VO - 1); row += 2) {
        vector_float a0, a1, scale_inv;
        vector_fp8_e4m3fn_t a_fp8, a0_fp8, a1_fp8;

        // Row `row+0`: Use 2 x storealign_pack_quarter
        // Row `row+1`: Use `or` + `storealign_pack`
        // Interleave those two ways to balance load between ALU (`or`) and store unit
        asc_loadalign_deintlv_postupdate(a0, a1, cur_output_accum_ptr, 2*NUM_FLOAT_IN_VEC);
        asc_loadalign_brc_elem2datablock_postupdate(scale_inv, cur_block_max_ptr, 8);
        asc_mul(a0, a0, scale_inv, full_mask);
        asc_mul(a1, a1, scale_inv, full_mask);

        vector_bf16 round0, round1;
        vcvt(round0, a0, full_mask, ROUND_R, RS_DISABLE, PART_ODD, MODE_ZEROING);
        vcvt(round1, a1, full_mask, ROUND_R, RS_DISABLE, PART_ODD, MODE_ZEROING);
        a0 = (vector_float&)round0;
        a1 = (vector_float&)round1;
        asc_float2e4m3_rn_sat(a0_fp8, a0, full_mask, ASC_DISPERSE_FIRST_QUARTER);
        asc_float2e4m3_rn_sat(a1_fp8, a1, full_mask, ASC_DISPERSE_SECOND_QUARTER);
        asc_or((vector_uint8_t&)a_fp8, (vector_uint8_t&)a0_fp8, (vector_uint8_t&)a1_fp8, full_mask);
        asc_storealign_pack_postupdate(fp8_ptr, (vector_uint32_t&)a_fp8, 32, full_mask);

        asc_loadalign_deintlv_postupdate(a0, a1, cur_output_accum_ptr, 2*NUM_FLOAT_IN_VEC);
        asc_loadalign_brc_elem2datablock_postupdate(scale_inv, cur_block_max_ptr, 8);
        asc_mul(a0, a0, scale_inv, full_mask);
        asc_mul(a1, a1, scale_inv, full_mask);

        vcvt(round0, a0, full_mask, ROUND_R, RS_DISABLE, PART_ODD, MODE_ZEROING);
        vcvt(round1, a1, full_mask, ROUND_R, RS_DISABLE, PART_ODD, MODE_ZEROING);
        a0 = (vector_float&)round0;
        a1 = (vector_float&)round1;
        asc_float2e4m3_rn_sat(a0_fp8, a0, full_mask, ASC_DISPERSE_FIRST_QUARTER);
        asc_float2e4m3_rn_sat(a1_fp8, a1, full_mask, ASC_DISPERSE_SECOND_QUARTER);
        asc_or((vector_uint8_t&)a_fp8, (vector_uint8_t&)a0_fp8, (vector_uint8_t&)a1_fp8, full_mask);
        asc_storealign_pack_postupdate(fp8_ptr, (vector_uint32_t&)a_fp8, 32, full_mask);
    }
    #pragma unroll 1
    for (uint32_t row = 0; row < MMA_M_PER_V; row += 2) {
        vector_float a0, a1, scale_inv;
        vector_fp8_e4m3fn_t a_fp8, a0_fp8, a1_fp8;

        // Row `row+0`: Use 2 x storealign_pack_quarter
        // Row `row+1`: Use `or` + `storealign_pack`
        // Interleave those two ways to balance load between ALU (`or`) and store unit
        asc_loadalign_deintlv_postupdate(a0, a1, cur_output_accum_ptr, 2*NUM_FLOAT_IN_VEC);
        asc_loadalign_brc_elem2datablock_postupdate(scale_inv, cur_block_max_ptr, 8);
        asc_mul(a0, a0, scale_inv, full_mask);
        asc_mul(a1, a1, scale_inv, full_mask);

        vector_bf16 round0, round1;
        asc_float2e4m3_rn_sat(a0_fp8, a0, full_mask, ASC_DISPERSE_FIRST_QUARTER);
        asc_float2e4m3_rn_sat(a1_fp8, a1, full_mask, ASC_DISPERSE_SECOND_QUARTER);
        asc_or((vector_uint8_t&)a_fp8, (vector_uint8_t&)a0_fp8, (vector_uint8_t&)a1_fp8, full_mask);
        asc_storealign_pack_postupdate(fp8_ptr, (vector_uint32_t&)a_fp8, 32, full_mask);

        asc_loadalign_deintlv_postupdate(a0, a1, cur_output_accum_ptr, 2*NUM_FLOAT_IN_VEC);
        asc_loadalign_brc_elem2datablock_postupdate(scale_inv, cur_block_max_ptr, 8);
        asc_mul(a0, a0, scale_inv, full_mask);
        asc_mul(a1, a1, scale_inv, full_mask);

        asc_float2e4m3_rn_sat(a0_fp8, a0, full_mask, ASC_DISPERSE_FIRST_QUARTER);
        asc_float2e4m3_rn_sat(a1_fp8, a1, full_mask, ASC_DISPERSE_SECOND_QUARTER);
        asc_or((vector_uint8_t&)a_fp8, (vector_uint8_t&)a0_fp8, (vector_uint8_t&)a1_fp8, full_mask);
        asc_storealign_pack_postupdate(fp8_ptr, (vector_uint32_t&)a_fp8, 32, full_mask);
    }
}


// FlashMLA's three-stage epilogue: emit normalized BF16 fragments 0..2, then the
// inverse-rotated final fragment. A third VF consumes the per-16 maxima to encode
// OCP group-32 scales and packs all four fragments directly for O-A.
template<bool IS_DECODE, bool SWA>
template <bool HAVE_PREVIOUS_OUTPUT_ACCUM, bool ROTARY>
__simd_vf__ void Kernel<IS_DECODE,SWA>::emit_output_vf(__ubuf__ UnifiedBufferMemoryPlan &ub_buf, uint32_t output_frag_idx,
                                                   uint32_t cur_o_frag_buf_idx, uint32_t job_idx) {
    const auto full = asc_create_mask_b8(PAT_ALL);
    vector_uint16_t msign;
    asc_duplicate_scalar(msign, uint16_t(0x7fff));
    __ubuf__ float *src = ub_buf.output_accum[output_frag_idx];
    __ubuf__ float *add = ub_buf.cur_output_frag[cur_o_frag_buf_idx][0];
    vector_float cosine, sine;
    const auto fmask = asc_create_mask_b8(PAT_ALL);
    const auto lower = asc_create_mask_b32(PAT_VL32);
    if constexpr (ROTARY) {
        vector_uint32_t lanes;
        asc_arange((vector_int32_t &)lanes, 0);
        asc_shiftleft_scalar(lanes, lanes, 27, fmask);
        asc_shiftright_scalar(lanes, lanes, 27, fmask);
        asc_loadalign(cosine, ub_buf.angles[job_idx % 4]);
        asc_loadalign(sine, ub_buf.angles[job_idx % 4], 32);
        asc_gather((vector_uint32_t &)cosine, (vector_uint32_t &)cosine, lanes);
        asc_gather((vector_uint32_t &)sine, (vector_uint32_t &)sine, lanes);
    }
#pragma unroll 1
    for (uint16_t head = 0; head < MMA_M_PER_V; ++head) {
        vector_bfloat16_t input;
        vector_uint16_t mag, blocks;
        vector_float e0, e1, denorm;
        asc_loadalign_brc(denorm, ub_buf.row_denorm[job_idx % NUM_ROW_DENORM_BUFS], head);
        auto cur_ptr = src + head * 128;
        asc_loadalign_deintlv_postupdate(e0, e1, cur_ptr, 128);
        if constexpr (HAVE_PREVIOUS_OUTPUT_ACCUM) {
            vector_float a0, a1;
            auto add_ptr = add + head * 128;
            asc_loadalign_deintlv_postupdate(a0, a1, add_ptr, 128);
            asc_add(e0, e0, a0, fmask);
            asc_add(e1, e1, a1, fmask);
        }
        asc_mul(e0, e0, denorm, fmask);
        asc_mul(e1, e1, denorm, fmask);
        vector_bfloat16_t t0, t1;
        asc_float2bfloat16_rn(t0, e0, fmask);
        asc_float2bfloat16_rn_v2(t1, e1, fmask);
        asc_or((vector_uint16_t &)input, (vector_uint16_t &)t0, (vector_uint16_t &)t1, full);
        if constexpr (ROTARY) {
            asc_bfloat162float(e0, input, fmask, ASC_POSITION_EVEN);
            asc_bfloat162float(e1, input, fmask, ASC_POSITION_ODD);
            vector_float r0, r1, cross;
            asc_mul(r0, e0, cosine, fmask);
            asc_mul(cross, e1, sine, fmask);
            asc_add(r0, r0, cross, fmask);
            asc_mul(r1, e1, cosine, fmask);
            asc_mul(cross, e0, sine, fmask);
            asc_sub(r1, r1, cross, fmask);
            asc_select(r0, e0, r0, lower);
            asc_select(r1, e1, r1, lower);
            asc_float2bfloat16_rn(t0, r0, fmask);
            asc_float2bfloat16_rn_v2(t1, r1, fmask);
            asc_or((vector_uint16_t &)input, (vector_uint16_t &)t0, (vector_uint16_t &)t1, full);
        }
        asc_and(mag, (vector_uint16_t &)input, msign, full);
        asc_reduce_max_datablock(blocks, mag, full);
        asc_storealign((__ubuf__ uint16_t *)ub_buf.o_block_max + output_frag_idx * 512 + head * 16, blocks,
                       asc_create_mask_b16(PAT_VL8));
        asc_storealign((__ubuf__ bf16 *)src, input, head * 128, full);
    }
}

template<bool IS_DECODE, bool SWA> __simd_vf__ void Kernel<IS_DECODE,SWA>::output_stage2(__ubuf__ UnifiedBufferMemoryPlan &ub_buf) {
    auto full = asc_create_mask_b8(PAT_ALL);
    vector_uint16_t zero, expbias;
    asc_duplicate_scalar(zero, uint16_t(0));
    asc_duplicate_scalar(expbias, uint16_t(254));
    // BF16 maxima are eight group-16 lanes per head in a 32-byte aligned line.
    // Gather adjacent lanes to form the four group-32 maxima of each head.
    vector_uint16_t idx, base, within;
    asc_arange((vector_int16_t &)idx, int16_t(0));
    asc_shiftright_scalar(base, idx, 2, full);
    asc_shiftleft_scalar(base, base, 4, full);
    asc_shiftleft_scalar(within, idx, 14, full);
    asc_shiftright_scalar(within, within, 13, full);
    asc_add(idx, base, within, full);
    vector_uint16_t idx1;
    asc_add_scalar(idx1, idx, uint16_t(1), full);
#pragma unroll 1
    for (uint16_t frag = 0; frag < 4; ++frag) {
        auto scales = ub_buf.o_scale_factors + frag * 128;
        auto inv = (__ubuf__ uint16_t *)ub_buf.o_block_max + frag * 256;
        vector_uint16_t code, recip;
        vector_uint16_t m0, m1;
        auto maxima = (__ubuf__ uint16_t *)ub_buf.o_block_max + frag * 512;
        m0 = asc_gather(maxima, idx, full);
        m1 = asc_gather(maxima, idx1, full);
        asc_max(code, m0, m1, full);
        asc_shiftright_scalar(code, code, 7, full);
        // UE8M0 code = max(0, floor(log2(amax)) - 8 + 127). Code zero maps payload to signed zero.
        asc_max_scalar(code, code, uint16_t(8), full);
        asc_add_scalar(code, code, uint16_t(-8), full);
        asc_storealign_pack((__ubuf__ uint16_t *)scales, code, full);
        asc_sub(recip, expbias, code, full);
        asc_shiftleft_scalar(recip, recip, 7, full);
        vector_bool is_zero;
        asc_eq_scalar(is_zero, code, uint16_t(0), full);
        asc_select(recip, zero, recip, is_zero);

        asc_storealign_intlv(inv, recip, recip);
    }
    asc_mem_bar(VST_VLD);
#pragma unroll 1
    for (uint16_t frag = 0; frag < 4; ++frag) {
        auto src = ub_buf.output_accum[frag];
        auto inv = (__ubuf__ uint16_t *)ub_buf.o_block_max + frag * 256;
        auto payload = (__ubuf__ uint8_t *)ub_buf.output_accum[0] + frag * (32 * 128);
        vector_uint16_t recip;
#pragma unroll 1
        for (uint16_t head = 0; head < MMA_M_PER_V; ++head) {
            vector_bfloat16_t input;
            asc_loadalign(input, (__ubuf__ bf16 *)src, head * 128);
            asc_loadalign_brc_elem2datablock_postupdate(recip, inv, 8);
            asc_mul(input, input, (vector_bfloat16_t &)recip, full);
            vector_float f0, f1;
            auto full32 = asc_create_mask_b8(PAT_ALL);
            asc_bfloat162float(f0, input, full32, ASC_POSITION_EVEN);
            asc_bfloat162float(f1, input, full32, ASC_POSITION_ODD);
            vector_fp8_e4m3fn_t out0, out1;
            asc_float2e4m3_rn_sat(out0, f0, full32, ASC_DISPERSE_FIRST_QUARTER);
            asc_float2e4m3_rn_sat(out1, f1, full32, ASC_DISPERSE_SECOND_QUARTER);
            asc_or((vector_uint8_t &)out0, (vector_uint8_t &)out0, (vector_uint8_t &)out1, asc_create_mask_b8(PAT_ALL));
            asc_storealign_pack((__ubuf__ uint32_t *)(payload + head * 128), (vector_uint32_t &)out0, full32);
        }
    }
}
__simd_vf__ inline void rotate_query_tail(__ubuf__ bf16* cur_q_frag_ptr, __ubuf__ float* angles) {
    constexpr unsigned D_ROPE = 64, FRACTAL_W = 16, MMA_M_PER_V = 32;
    auto full_mask = asc_create_mask_b16(PAT_ALL);
    auto cur_rope_cos_buf_ptr = angles;
    auto cur_rope_sin_buf_ptr = angles + 32;
    #pragma unroll 1
    for (uint32_t i = 0; i < D_ROPE / FRACTAL_W; ++i) {
        vector_float rope_cos, rope_sin, neg_sin;
        asc_loadalign_brc_datablock_postupdate(rope_cos, cur_rope_cos_buf_ptr, 8);
        asc_loadalign_brc_datablock_postupdate(rope_sin, cur_rope_sin_buf_ptr, 8);
        asc_neg(neg_sin, rope_sin, full_mask);

        static_assert(MMA_M_PER_V % (NUM_BF16_IN_VEC / FRACTAL_W) == 0);
        #pragma unroll
        for (uint32_t j = 0; j < MMA_M_PER_V / (NUM_BF16_IN_VEC / FRACTAL_W); ++j) {
            vector_bf16 data;
            asc_loadalign(data, cur_q_frag_ptr);
            vector_float data_even, data_odd;
            asc_bfloat162float(data_even, data, full_mask, ASC_POSITION_EVEN);
            asc_bfloat162float(data_odd, data, full_mask, ASC_POSITION_ODD);
            vector_float data_even_mul_sin, data_odd_mul_neg_sin;
            asc_mul(data_even_mul_sin, data_even, rope_sin, full_mask);
            asc_mul(data_odd_mul_neg_sin, data_odd, neg_sin, full_mask);
            asc_mul(data_even, data_even, rope_cos, full_mask);
            asc_add(data_even, data_even, data_odd_mul_neg_sin, full_mask);
            asc_mul(data_odd, data_odd, rope_cos, full_mask);
            asc_add(data_odd, data_odd, data_even_mul_sin, full_mask);
            vector_bf16 data_even_bf16, data_odd_bf16;
            asc_float2bfloat16_rn(data_even_bf16, data_even, full_mask);
            asc_float2bfloat16_rn_v2(data_odd_bf16, data_odd, full_mask);
            asc_or((vector_uint16_t&)data, (vector_uint16_t&)data_even_bf16, (vector_uint16_t&)data_odd_bf16, full_mask);
            asc_storealign_postupdate(cur_q_frag_ptr, data, NUM_BF16_IN_VEC, full_mask);
        }
    }
}

// Ascend mixed-core prefill: compute the last nonempty compressed tile on-device, preserving interior holes.
__simd_vf__ inline void scan_tail_tiles(__ubuf__ uint32_t *rows, __ubuf__ uint32_t *ends, uint32_t count,uint32_t kvrows) {
    auto full=asc_create_mask_b32(PAT_ALL);
    #pragma unroll 1
    for(uint16_t j=0; j<count; ++j){
        vector_uint32_t last;
        asc_duplicate_scalar(last,128u);
        #pragma unroll
        for(uint16_t t=0;t<8;++t){
            vector_uint32_t indices;
            asc_loadalign_postupdate(indices,rows,64);
            vector_bool valid;
            asc_lt_scalar(valid,indices,kvrows,full);
            vdup(last,(3u+t)*64u,valid,MODE_MERGING);
        }
        vector_uint32_t last_tile;
        asc_reduce_max(last_tile,last,full);
        asc_storealign_1st_postupdate(ends,last_tile,1);
    }
}

template<bool IS_DECODE, bool SWA>
__aicore__ __attribute__((always_inline)) inline void Kernel<IS_DECODE,SWA>::run(const Params& params, uint32_t worker, uint32_t workers, uint32_t lane) {
    // The persistent executor already initialized the core and FFTS state.

    // An AI core processes head [this_ai_core_start_head_idx, this_ai_core_start_head_idx + H_Q_PER_AI_CORE)
    // Bisheng doesn't optimize get_block_idx()%1, hence the lazy initialization of the two offsets.

    uint32_t this_ai_core_start_head_idx = 0;

    struct OuterLoopArgs {
        uint32_t job_idx;
        uint32_t batch_or_s_q_idx;  // For prefill, it's s_q_idx; for decoding, it's batch_idx (since params.b must be 1)
        uint32_t num_topk_blocks, topk_length;
        uint32_t num_orig_topk_blocks, extra_topk_length;    // Only decoding have `num_orig_topk_blocks` and `extra_topk_length`

        __aicore__ bool is_valid() {
            return batch_or_s_q_idx != 0xFFFFFFFFu;
        }
    };

    // For modest worker queues, scan the actual 512 compressed indices per row.
    // All three cores must agree on the loop bound. Keep the two SWA tiles,
    // every interior hole, and the last tile containing a valid workspace row.
    // Longer queues or callers supplying lengths use the ordinary pipeline.
    constexpr uint32_t MaxTrimJobs=64;
    const uint32_t my_jobs = (params.b-1u-worker)/workers+1u;
    const bool trim_rows = !IS_DECODE && !SWA && params.topk==640 && !params.topk_length && !params.extra_topk && my_jobs<=MaxTrimJobs;
    uint32_t live[MaxTrimJobs];
    auto _get_outer_loop_args = [&](uint32_t job_idx, uint32_t s_q_idx) __aicore__ -> OuterLoopArgs {
        if constexpr (SWA) return {job_idx,s_q_idx,2u,128u,2u,0u};
        uint32_t topk_length = params.topk_length != nullptr ? (uint32_t)params.topk_length[s_q_idx] : params.topk;
        if(trim_rows) topk_length=live[job_idx];
        uint32_t num_topk_blocks = max((topk_length + B_TOPK - 1) / B_TOPK, 2u);    // Each q token must have at least 2 blocks, since we may enable partial copy out
        uint32_t extra_topk_length, num_orig_topk_blocks;
        {
            extra_topk_length = params.extra_topk_length != nullptr ? (uint32_t)params.extra_topk_length[s_q_idx] : params.extra_topk;
            uint32_t num_extra_topk_blocks = (extra_topk_length + B_TOPK - 1) / B_TOPK;
            num_orig_topk_blocks = num_topk_blocks;
            num_topk_blocks += num_extra_topk_blocks;
        }
        return {job_idx, s_q_idx, num_topk_blocks, topk_length, num_orig_topk_blocks, extra_topk_length};
    };

    auto get_first_job = [&]() __aicore__ -> OuterLoopArgs {
        return _get_outer_loop_args(0u, worker);
    };

    auto get_next_job = [&](const OuterLoopArgs &cur_job) __aicore__ -> OuterLoopArgs {
        const uint32_t total_q = params.b;
        uint32_t nxt_s_q_idx = cur_job.batch_or_s_q_idx + workers;
        if (nxt_s_q_idx >= total_q) {
            return OuterLoopArgs {
                cur_job.job_idx + 1,
                0xFFFFFFFFu
            };
        } else {
            return _get_outer_loop_args(
                cur_job.job_idx + 1,
                nxt_s_q_idx
            );
        }
    };

    __ubuf__ UnifiedBufferMemoryPlan* ub_buf_ptr = (__ubuf__ UnifiedBufferMemoryPlan*)0;
    __ubuf__ UnifiedBufferMemoryPlan& ub_buf = *ub_buf_ptr;

    // Since L1 buffer is splitted into two bank groups (the first one spans address 0 ~ 256K while the second one spans address 256K ~ 512K), we split every buffer into two parts to balance load between those two bank groups
    __cbuf__ bf16* l1_q_buf_lo = (__cbuf__ bf16*)(0*1024);
    __cbuf__ bf16* l1_gathered_kv_buf_lo = (__cbuf__ bf16*)(32*2*1024);    // NUM_L1_KV_BUFS*B_TOPK_PER_V*D_QK
    __cbuf__ bf16* l1_s_buf = (__cbuf__ bf16*)(256*1024 - 64*64*sizeof(bf16)/2);
    __cbuf__ bf16* l1_gathered_kv_buf_hi = (__cbuf__ bf16*)(288*1024);    // NUM_L1_KV_BUFS*B_TOPK_PER_V*D_QK
    __cbuf__ bf16* l1_q_buf_hi = (__cbuf__ bf16*)((512-32*2)*1024);

    volatile __ssbuf__ SSBufferMemoryPlan& ss_buf = *(volatile __ssbuf__ SSBufferMemoryPlan*)(AscendC::GetSsbufBaseAddr());

    if(trim_rows){
        if ASC_IS_AIV {
            for(unsigned base_job=0;base_job<my_jobs;base_job+=8) {
                unsigned chunk=min(8u,my_jobs-base_job);
            __ubuf__ uint32_t* scratch=(__ubuf__ uint32_t*)ub_buf.output_accum[0];
            __gm__ uint32_t* idx=(__gm__ uint32_t*)params.indices+(uint64_t)worker*params.stride_indices_b+128+(uint64_t)base_job*workers*params.stride_indices_b;
            asc_copy_gm2ub_align(scratch,idx,chunk,512u*4u,0u,0u,false,asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,(uint64_t)workers*params.stride_indices_b*4u,512u*4u);
            set_flag(PIPE_MTE2,PIPE_V,EVENT_ID7);
            wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID7);
            scan_tail_tiles(scratch,ub_buf.live_ends,chunk,params.rows);
            set_flag(PIPE_V,PIPE_S,EVENT_ID7);
            wait_flag(PIPE_V,PIPE_S,EVENT_ID7);
            asc_ub_dcci_single(ub_buf.live_ends);
            #pragma unroll 1
            for(unsigned j=0;j<chunk;++j){
                live[j+base_job]=ub_buf.live_ends[j];
                if(lane==0) ss_buf.live_ends[j+base_job]=live[j+base_job];
            }
            }
            AscendC::CrossCoreSetFlag<4,PIPE_S>(CrossCoreFlags::SS_BUFFER_FULL_V2C);
        } else {
            cross_core_wait_flag_2aiv<PIPE_S>(CrossCoreFlags::SS_BUFFER_FULL_V2C);
            #pragma unroll 1
            for(unsigned j=0;j<my_jobs;++j) live[j]=ss_buf.live_ends[j];
        }
    }
    if ASC_IS_AIV {
        // VECTOR Core

        int64_t pc = asc_get_program_counter() & 0xFFFFFFFFFFFF;
        asc_icache_preload(reinterpret_cast<void *>(pc), 8);    // 8 = 16K (AIV's icache size) / 2K

        uint32_t subblock_idx = lane;
        uint32_t this_subblock_start_head_idx = this_ai_core_start_head_idx + subblock_idx * MMA_M_PER_V;
        uint32_t num_this_subblock_valid_heads = H_Q_PER_AI_CORE >= subblock_idx * MMA_M_PER_V ? min(H_Q_PER_AI_CORE - subblock_idx * MMA_M_PER_V, MMA_M_PER_V) : 0;   // AIV0 processes head [this_ai_core_start_head_idx, this_ai_core_start_head_idx + MMA_M_PER_V) and AIV1 processes the rest of this AI core's head half
        asc_set_gm2ub_loop_size(1ul, 1ul);
        asc_set_ub2gm_loop_size(1ul, 1ul);
        set_ctrl((get_ctrl() & ~((1ull<<48)|(1ull<<60))) | (1ull<<49) | (1ull<<50)); // Let the scalar core use dcache as the cache when reading from UB

        if constexpr (HAVE_ATTN_SINK) {
            asc_copy_gm2ub_align(ub_buf.attn_sink, params.attn_sink + this_subblock_start_head_idx, num_this_subblock_valid_heads * sizeof(float));
            set_flag(PIPE_MTE2, PIPE_V, event_t(VectorCoreFlags::ATTN_SINK_FULL));
        }

        AscendC::CrossCoreSetFlag<4, PIPE_S>(CrossCoreFlags::UBUF_P_EMPTY);
        #pragma unroll
        for (uint32_t i = 0; i < NUM_OUTPUT_FRAG_BUFS; ++i)
            AscendC::CrossCoreSetFlag<4, PIPE_S>(CrossCoreFlags::UBUF_O_FRAG_EMPTY+i);
        #pragma unroll
        for (uint32_t i = 0; i < NUM_OUTPUT_FRAGS; ++i)
            AscendC::CrossCoreSetFlag<4, PIPE_S>(CrossCoreFlags::UBUF_O_ACCUM_EMPTY+i);

        auto prefetch_trig = [&](const OuterLoopArgs &args, uint32_t kv_block_idx) __aicore__ {
            if (kv_block_idx != 0)
                return;
            unsigned slot = args.job_idx % NUM_ROPE_COS_SIN_BUFS;
            auto angles = ub_buf.angles[slot];
            auto row = args.batch_or_s_q_idx;
            if (args.job_idx >= NUM_ROPE_COS_SIN_BUFS)
                wait_flag(PIPE_V, PIPE_MTE2, event_t(VectorCoreFlags::ROPE_COS_SIN_BUF_EMPTY + slot));
            asc_copy_gm2ub_align(angles, params.cos + row * 32, 128);
            asc_copy_gm2ub_align(angles + 32, params.sin + row * 32, 128);
            set_flag(PIPE_MTE2, PIPE_V, event_t(VectorCoreFlags::ROPE_COS_SIN_BUF_FULL + slot));
        };
        auto run_q_rope = [&](const OuterLoopArgs& args, uint32_t kv_block_idx) __aicore__ {
            if(kv_block_idx!=0) return;
            unsigned slot=args.job_idx % NUM_ROPE_COS_SIN_BUFS;
            auto angles=ub_buf.angles[slot];
            wait_flag(PIPE_MTE2, PIPE_V, event_t(VectorCoreFlags::ROPE_COS_SIN_BUF_FULL + slot));
            AscendC::CrossCoreWaitFlag<4, PIPE_V>(CrossCoreFlags::UBUF_Q_FRAG_FULL);
            rotate_query_tail(ub_buf.query_tail, angles);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID6);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID6);
            auto q_l1 = (subblock_idx ? l1_q_buf_hi : l1_q_buf_lo)
                      + (args.job_idx % NUM_L1_Q_BUFS) * MMA_M_PER_V * D_QK + MMA_M_PER_V * (D_QK - 64);
            asc_copy_ub2l1(q_l1, ub_buf.query_tail, MMA_M_PER_V * 64 * sizeof(bf16));
            AscendC::CrossCoreSetFlag<4, PIPE_MTE3>(CrossCoreFlags::L1_Q_ROPE_FRAG_FULL);
        };

        auto dispatch_cache_format = [&](bool is_extra, auto&& action) __aicore__ {
            if constexpr (MODEL_TYPE == EXTRA_MODEL_TYPE) {
                action.template operator()<MODEL_TYPE>();
            } else if (is_extra) {
                action.template operator()<EXTRA_MODEL_TYPE>();
            } else {
                action.template operator()<MODEL_TYPE>();
            }
        };

        auto clear_all_kv_bufs = [&]() __aicore__ {
            #pragma unroll 1
            for (uint32_t i = 0; i < NUM_UB_KV_BUFS; ++i) {
                get_buf(PIPE_V, VectorCoreBufIDs::GATHERED_KV + i, false);
                clear_kv_buf_vf(ub_buf, i);
                rls_buf(PIPE_V, VectorCoreBufIDs::GATHERED_KV + i, false);
            }
        };

        auto run_issue_index_fetch = [&](const OuterLoopArgs &args, uint32_t kv_block_idx) __aicore__ {
            // Fetch the indices of the KV block group that `kv_block_idx` belongs to
            // (`INDEX_BLOCK_SIZE / B_TOPK` KV blocks per group)
            bool is_extra_kv = kv_block_idx >= args.num_orig_topk_blocks;
            uint32_t partial_kv_block_idx = is_extra_kv ? kv_block_idx - args.num_orig_topk_blocks : kv_block_idx;
            if (partial_kv_block_idx % (INDEX_BLOCK_SIZE / B_TOPK) != 0)
                return;

            uint32_t topk_length = is_extra_kv ? args.extra_topk_length : args.topk_length;
            uint32_t index_copy_len = min(INDEX_BLOCK_SIZE, topk_length - partial_kv_block_idx * B_TOPK);
            __gm__ int* index_base;
            {
                index_base =
                    (is_extra_kv ? params.extra_indices : params.indices) +
                    args.batch_or_s_q_idx * (is_extra_kv ? params.stride_extra_indices_b : params.stride_indices_b) +
                    partial_kv_block_idx * B_TOPK;
            }
            get_buf(PIPE_MTE2, VectorCoreBufIDs::RAW_INDICES, false);
            asc_copy_gm2ub(
                ub_buf.indices,
                index_base,
                index_copy_len * sizeof(int32_t)
            );
            rls_buf(PIPE_MTE2, VectorCoreBufIDs::RAW_INDICES, false);
        };

        uint32_t cur_index_buf_for_run_process_index = 0;
        auto run_process_index = [&](const OuterLoopArgs &args, uint32_t kv_block_idx) __aicore__ {
            bool is_extra_kv = kv_block_idx >= args.num_orig_topk_blocks;
            uint32_t partial_kv_block_idx = is_extra_kv ? kv_block_idx - args.num_orig_topk_blocks : kv_block_idx;
            if (partial_kv_block_idx % (INDEX_BLOCK_SIZE / B_TOPK) != 0)
                return;

            // Some 9.3 SDK builds declare asc_dcci_entire_ub without its
            // inline definition. Use the same UB-only DCCI instruction.
            dcci((__ubuf__ int64_t*)0, cache_line_t::ENTIRE_DATA_CACHE, dcci_dst_t::CACHELINE_UB);

            uint32_t topk_length = is_extra_kv ? args.extra_topk_length : args.topk_length;
            uint32_t valid_len = topk_length - partial_kv_block_idx * B_TOPK;
            get_buf(PIPE_V, VectorCoreBufIDs::RAW_INDICES, false);
            get_buf(PIPE_V, VectorCoreBufIDs::PROCESSED_INDICES, false);
            {
                uint32_t rows = is_extra_kv ? params.extra_rows : params.rows;
                uint32_t bytes = IS_DECODE ? (is_extra_kv ? FP4Format::BYTES_PER_TOKEN : FP8Format::BYTES_PER_TOKEN) : D_QK * sizeof(bf16);
                process_kv_index_vf<MODEL_TYPE>(ub_buf, cur_index_buf_for_run_process_index, rows, 0, valid_len, bytes);
            }
            rls_buf(PIPE_V, VectorCoreBufIDs::PROCESSED_INDICES, false);
            rls_buf(PIPE_V, VectorCoreBufIDs::RAW_INDICES, false);
            if (args.job_idx == 0 && kv_block_idx == 0) {
                // kv_nd2nz_vf(ub_buf, 0);  // VF Warmup
            }
            advance_ring<NUM_INDEX_BUFS>(cur_index_buf_for_run_process_index);
        };

        uint32_t cur_run_issue_kv_gather_kv_buf_idx = 0u;   // Self-incremental
        auto run_issue_kv_gather = [&](const OuterLoopArgs &args, uint32_t kv_block_idx) __aicore__ {
            // Gather two complete tokens (raw + scales for decode) with one MTE2 instruction.
            bool is_extra_kv = kv_block_idx >= args.num_orig_topk_blocks;
            uint32_t partial_kv_block_idx = is_extra_kv ? kv_block_idx - args.num_orig_topk_blocks : kv_block_idx;
            uint32_t kv_block_idx_in_group = partial_kv_block_idx % (INDEX_BLOCK_SIZE / B_TOPK);

            uint32_t kv_buf_idx = cur_run_issue_kv_gather_kv_buf_idx;
            advance_ring<NUM_UB_KV_BUFS>(cur_run_issue_kv_gather_kv_buf_idx);
            get_buf(PIPE_MTE2, VectorCoreBufIDs::GATHERED_KV + kv_buf_idx, false);

            __ubuf__ int64_t* cur_ub_global_kv_ptr_offset = ub_buf.global_kv_ptr_offset + (kv_block_idx_in_group*B_TOPK + subblock_idx*B_TOPK_PER_V)/2;
            __ubuf__ int64_t* cur_ub_src_stride_in_gather2_ptr = ub_buf.src_stride_in_gather2 + (kv_block_idx_in_group*B_TOPK + subblock_idx*B_TOPK_PER_V)/2;
            get_buf(PIPE_S, VectorCoreBufIDs::PROCESSED_INDICES, false);

            if constexpr (IS_DECODE) {
                dispatch_cache_format(is_extra_kv, [&]<ModelType CACHE_MODEL_TYPE>() __aicore__ {
                    using F = KVCacheFormat<CACHE_MODEL_TYPE>;
                    static constexpr uint32_t UB_TOKEN_BYTES = F::IS_FP4 ? FP4_UB_TOKEN_BYTES : FP8_UB_TOKEN_BYTES;
                    __ubuf__ uint8_t* dst;
                    if constexpr (F::IS_FP4) dst = ub_buf.gathered_kv_fp4[kv_buf_idx][0];
                    else dst = (__ubuf__ uint8_t*)ub_buf.gathered_kv[kv_buf_idx][0];
                    __gm__ uint8_t* kv_base = (__gm__ uint8_t*)(is_extra_kv ? params.extra_kv : params.kv);
                    if (!is_extra_kv && params.topk == 128 && ub_buf.window_is_contiguous) {
                        asc_copy_gm2ub_align(dst, kv_base + cur_ub_global_kv_ptr_offset[0], B_TOPK_PER_V,
                            F::BYTES_PER_TOKEN, 0, 0, false, asc_load_l2_cache_mode::NOTALLOC_KEEP,
                            F::BYTES_PER_TOKEN, UB_TOKEN_BYTES);
                    } else {
                    #pragma unroll
                    for (uint32_t i = 0; i < B_TOPK_PER_V / 2; ++i) {
                        uint64_t offset = cur_ub_global_kv_ptr_offset[i];
                        uint32_t bursts = offset != uint64_t(is_extra_kv ? params.extra_rows : params.rows) * F::BYTES_PER_TOKEN ? 2 : 0;
                            asc_copy_gm2ub_align(dst, kv_base + offset, bursts,
                                F::BYTES_PER_TOKEN, 0, 0, false,
                                NUM_HEAD_SPLITS > 1 ? asc_load_l2_cache_mode::NORMAL_LAST_VICTIM
                                                   : asc_load_l2_cache_mode::NOTALLOC_KEEP, // When use the decoding kernel to perform prefill-like work, adjusting this may have benefit
                                cur_ub_src_stride_in_gather2_ptr[i], UB_TOKEN_BYTES);
                        dst += 2 * UB_TOKEN_BYTES;
                    }
                    }
                });
            } else {
                __ubuf__ gathered_kv_t* cur_ub_gathered_kv_ptr = ub_buf.gathered_kv[kv_buf_idx][0];
                uint64_t invalid_global_kv_ptr_offset = (uint64_t)(is_extra_kv ? params.extra_rows : params.rows) * D_QK * sizeof(bf16);
                #pragma unroll
                for (uint32_t i = 0; i < B_TOPK_PER_V / 2; i += 1) {
                    uint64_t cur_global_kv_ptr_offset = cur_ub_global_kv_ptr_offset[i];
                    __gm__ gathered_kv_t* cur_base_ptr = (__gm__ gathered_kv_t*)((__gm__ char*)(is_extra_kv ? params.extra_kv : params.kv) + cur_global_kv_ptr_offset);
                    uint32_t n_burst = cur_global_kv_ptr_offset != invalid_global_kv_ptr_offset ? 2 : 0;
                    asc_copy_gm2ub_align(
                        (__ubuf__ gathered_kv_t*)cur_ub_gathered_kv_ptr,
                        cur_base_ptr,
                        n_burst,   // Skip the load if both indices are invalid to avoid one L2 slice being congested
                        D_QK * sizeof(gathered_kv_t),
                        0, 0, false,
                        asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,
                        *(cur_ub_src_stride_in_gather2_ptr+i),
                        D_QK * sizeof(gathered_kv_t)
                    );
                    cur_ub_gathered_kv_ptr += 2 * D_VO;
                }
            }

            rls_buf(PIPE_S, VectorCoreBufIDs::PROCESSED_INDICES, false);
            rls_buf(PIPE_MTE2, VectorCoreBufIDs::GATHERED_KV + kv_buf_idx, false);
        };

        uint32_t run_kv_nd2nz_and_push_to_cube_kv_buf_idx = 0u;   // Self-incremental
        uint32_t run_kv_nd2nz_and_push_to_cube_l1_kv_buf_idx = 0u;
        auto run_kv_nd2nz_and_push_to_cube = [&](const OuterLoopArgs &args, uint32_t kv_block_idx) __aicore__ {
            uint32_t kv_buf_idx = run_kv_nd2nz_and_push_to_cube_kv_buf_idx;
            advance_ring<NUM_UB_KV_BUFS>(run_kv_nd2nz_and_push_to_cube_kv_buf_idx);
            get_buf(PIPE_V, VectorCoreBufIDs::GATHERED_KV + kv_buf_idx, false);
            get_buf(PIPE_V, VectorCoreBufIDs::KV_IN_NZ, false);
            if constexpr (!IS_DECODE) {
                kv_nd2nz_for_prefill_vf(ub_buf, kv_buf_idx);
            } else {
                dispatch_cache_format(kv_block_idx >= args.num_orig_topk_blocks, [&]<ModelType CACHE_MODEL_TYPE>() __aicore__ {
                    kv_dequant_and_nd2nz_for_decode_vf<CACHE_MODEL_TYPE>(ub_buf, kv_buf_idx);
                });
            }
            rls_buf(PIPE_V, VectorCoreBufIDs::KV_IN_NZ, false);
            rls_buf(PIPE_V, VectorCoreBufIDs::GATHERED_KV + kv_buf_idx, false);

            uint32_t l1_kv_buf_idx = run_kv_nd2nz_and_push_to_cube_l1_kv_buf_idx;
            advance_ring<NUM_L1_KV_BUFS>(run_kv_nd2nz_and_push_to_cube_l1_kv_buf_idx);
            get_buf(PIPE_MTE3, VectorCoreBufIDs::KV_IN_NZ, false);
            AscendC::CrossCoreWaitFlag<4, PIPE_MTE3>(CrossCoreFlags::L1_KV_BUF_EMPTY+l1_kv_buf_idx);
            asc_copy_ub2l1(
                (subblock_idx?l1_gathered_kv_buf_hi:l1_gathered_kv_buf_lo) + l1_kv_buf_idx*(B_TOPK_PER_V*D_QK),
                ub_buf.gathered_kv_in_nz,
                D_QK / FRACTAL_W,
                B_TOPK_PER_V * FRACTAL_W * sizeof(bf16) / 32,
                /*src_gap=*/ 1,
                /*dst_gap=*/ 0
            );
            AscendC::CrossCoreSetFlag<4, PIPE_MTE3>(CrossCoreFlags::L1_KV_BUF_FULL+l1_kv_buf_idx);
            rls_buf(PIPE_MTE3, VectorCoreBufIDs::KV_IN_NZ, false);

            if (args.job_idx == 0 && kv_block_idx == 2) {
                // VF warmup - prevent the cache-miss-like behaviour when we call one VF for the first time
                // get_final_output_vf<false>(ub_buf, 0, 0, 0, 0, true);
            }
        };

        uint32_t cur_index_buf_idx_for_softmax = NUM_INDEX_BUFS - 1;
        auto run_softmax = [&](const OuterLoopArgs &args, uint32_t kv_block_idx) __aicore__ {
            bool is_last_block = kv_block_idx+1 == args.num_topk_blocks;
            bool is_extra_kv = kv_block_idx >= args.num_orig_topk_blocks;
            uint32_t partial_kv_block_idx = is_extra_kv ? kv_block_idx - args.num_orig_topk_blocks : kv_block_idx;
            if (partial_kv_block_idx % (INDEX_BLOCK_SIZE / B_TOPK) == 0)
                advance_ring<NUM_INDEX_BUFS>(cur_index_buf_idx_for_softmax);

            AscendC::CrossCoreWaitFlag<4, PIPE_V>(CrossCoreFlags::UBUF_P_FULL);
            get_buf(PIPE_V, VectorCoreBufIDs::FINAL_LOGITS_LSE + (args.job_idx&1), false);
            uint32_t s_kv = is_extra_kv ? params.extra_rows : params.rows;
            asc_ub_dcci_single(ub_buf.row_max_max_delta);
            uint32_t ub_indices_arr_offset = (partial_kv_block_idx % (INDEX_BLOCK_SIZE / B_TOPK)) * (B_TOPK / 2);
            // The BF16 table merges the 128 SWA slots and compressed selection into one segment.
            // The draft window can start with sparse tiles and gain a new peak
            // in either of the later tiles. Use the same partial-tile rescale.
            const bool draft_window = IS_DECODE && params.extra_topk == 0 && params.topk > 128;
            bool check_partial_tile = IS_DECODE ? (draft_window || kv_block_idx == args.num_orig_topk_blocks)
                                                : params.topk > 128 && kv_block_idx == 128 / B_TOPK;
            if (kv_block_idx == 0) {
                softmax_vf<true>(ub_buf, params.sm_scale, args.job_idx, kv_block_idx, cur_index_buf_idx_for_softmax, ub_indices_arr_offset, s_kv, subblock_idx, check_partial_tile);
            } else {
                softmax_vf<false>(ub_buf, params.sm_scale, args.job_idx, kv_block_idx, cur_index_buf_idx_for_softmax, ub_indices_arr_offset, s_kv, subblock_idx, check_partial_tile);
            }
            rls_buf(PIPE_V, VectorCoreBufIDs::FINAL_LOGITS_LSE + (args.job_idx&1), false);
            set_flag(PIPE_V, PIPE_MTE3, event_t(VectorCoreFlags::S_FULL));
            if (kv_block_idx != 0) {
                set_flag(PIPE_V, PIPE_S, event_t(VectorCoreFlags::ROW_MAX_MAX_DELTA_FULL));
            }

            wait_flag(PIPE_V, PIPE_MTE3, event_t(VectorCoreFlags::S_FULL));
            AscendC::CrossCoreWaitFlag<4, PIPE_MTE3>(CrossCoreFlags::L1_S_EMPTY);
            asc_copy_ub2l1(
                l1_s_buf + subblock_idx * MMA_M_PER_V * FRACTAL_W,
                (__ubuf__ bf16*)ub_buf.p,
                B_TOPK / FRACTAL_W,
                MMA_M_PER_V * FRACTAL_W * sizeof(bf16) / 32,
                MMA_M_PER_V * FRACTAL_W * sizeof(bf16) / 32,
                (MMA_M - MMA_M_PER_V) * FRACTAL_W * sizeof(bf16) / 32
            );
            AscendC::CrossCoreSetFlag<4, PIPE_MTE3>(CrossCoreFlags::L1_S_FULL);
            AscendC::CrossCoreSetFlag<4, PIPE_MTE3>(CrossCoreFlags::UBUF_P_EMPTY);
        };

        auto run_get_final_lse_and_denorm = [&](const OuterLoopArgs &args, uint32_t kv_block_idx) __aicore__ {
            if (kv_block_idx+1 == args.num_topk_blocks) {
                if constexpr (HAVE_ATTN_SINK) {
                    if (args.job_idx == 0)
                        wait_flag(PIPE_MTE2, PIPE_V, event_t(VectorCoreFlags::ATTN_SINK_FULL));
                }
                get_buf(PIPE_V, VectorCoreBufIDs::FINAL_LOGITS_LSE + (args.job_idx&1), false);
                get_final_lse_and_denorm_vf(ub_buf, args.job_idx, params.sm_scale);
                rls_buf(PIPE_V, VectorCoreBufIDs::FINAL_LOGITS_LSE + (args.job_idx&1), false);

                if (params.lse != nullptr) {
                    get_buf(PIPE_MTE3, VectorCoreBufIDs::FINAL_LOGITS_LSE + (args.job_idx&1), false);
                    uint64_t off = (uint64_t)args.batch_or_s_q_idx * H_Q + this_subblock_start_head_idx;
                    if constexpr (!IS_DECODE)
                        asc_copy_ub2gm_align(params.max_logits + off, ub_buf.row_max[args.job_idx&1], num_this_subblock_valid_heads * sizeof(float));
                    asc_copy_ub2gm_align(params.lse + off, ub_buf.row_sum[args.job_idx&1], num_this_subblock_valid_heads * sizeof(float));
                    rls_buf(PIPE_MTE3, VectorCoreBufIDs::FINAL_LOGITS_LSE + (args.job_idx&1), false);
                }
            }
        };

        auto run_set_is_rescale_triggered_flag = [&](const OuterLoopArgs &args, uint32_t kv_block_idx) __aicore__ {
            if (kv_block_idx > 0) {
                wait_flag(PIPE_V, PIPE_S, event_t(VectorCoreFlags::ROW_MAX_MAX_DELTA_FULL));
                ss_buf.is_rescale_triggered[args.job_idx%8][kv_block_idx%8][subblock_idx] = ub_buf.row_max_max_delta[args.job_idx&1][kv_block_idx&1] > 0.f;
                AscendC::CrossCoreSetFlag<4, PIPE_S>(CrossCoreFlags::SS_BUFFER_FULL_V2C);
            }
        };

        uint32_t o_copy_idx = 0u;   // Private to `run_scale_o` and `run_o_copy_out`, marks whether this O block is the first one sent from FixPipe, and is resetted upon every request
        auto run_scale_o = [&](const OuterLoopArgs &args, uint32_t kv_block_idx) __aicore__ {
            if (kv_block_idx == 0) {
                o_copy_idx = 0;
                return;
            }

            AscendC::CrossCoreWaitFlag<4, PIPE_S>(CrossCoreFlags::SS_BUFFER_FULL_C2V);
            uint64_t t = *(volatile __ssbuf__ uint64_t*)ss_buf.is_rescale_triggered[args.job_idx%8][kv_block_idx%8];
            bool is_rescale_triggered = t > 0;   // Trigger o copy out when at least one VECTOR Core requires rescaling

            if (is_rescale_triggered) {
                static_assert(D_VO % OUTPUT_FRAG_D_VO == 0);
                #pragma unroll 1
                for (uint32_t i = 0; i < D_VO / OUTPUT_FRAG_D_VO; ++i) {
                    uint32_t cur_o_frag_buf_idx = i % NUM_OUTPUT_FRAG_BUFS;
                    get_buf(PIPE_V, VectorCoreBufIDs::O_ACCUM + i, false);
                    AscendC::CrossCoreWaitFlag<4, PIPE_V>(CrossCoreFlags::UBUF_O_FRAG_FULL+cur_o_frag_buf_idx);
                    if (o_copy_idx == 0) {
                        add_and_scale_o_vf<false>(ub_buf, i, cur_o_frag_buf_idx, params.sm_scale, args.job_idx, kv_block_idx);
                    } else {
                        add_and_scale_o_vf<true>(ub_buf, i, cur_o_frag_buf_idx, params.sm_scale, args.job_idx, kv_block_idx);
                    }
                    AscendC::CrossCoreSetFlag<4, PIPE_V>(CrossCoreFlags::UBUF_O_FRAG_EMPTY+cur_o_frag_buf_idx);
                    rls_buf(PIPE_V, VectorCoreBufIDs::O_ACCUM + i, false);
                }
                o_copy_idx += 1;
            }
        };

        static constexpr uint32_t NUM_PARTIAL_COPY_OUT_STAGES = 3;

        uint32_t cur_partial_copy_out_stage_idx = 0u;    // We expect the systolic array to call run_o_copy_out for NUM_PARTIAL_COPY_OUT_STAGES consecutive times
        uint32_t backup_o_copy_idx = 0u;    // Copied from `o_copy_idx` during stage 0, since `o_copy_idx` may be overwritten by later blocks
        auto run_o_copy_out = [&](const OuterLoopArgs &args, uint32_t kv_block_idx) __aicore__ {
            bool is_last_block = kv_block_idx+1 == args.num_topk_blocks;
            if (!is_last_block)
                return;

            uint32_t partial_copy_out_stage_idx = cur_partial_copy_out_stage_idx;
            advance_ring<NUM_PARTIAL_COPY_OUT_STAGES>(cur_partial_copy_out_stage_idx);

            if (partial_copy_out_stage_idx == 0) {
                backup_o_copy_idx = o_copy_idx;
            }
            bool have_previous_output_accum = backup_o_copy_idx > 0;

            /*
            Rules for using output frag / accumulators, as well as waiting & signalling the CrossCoreFlags:

            If the current q token never triggers O rescale, then:
            - FixPipe waits for `CrossCoreFlags::UBUF_O_ACCUM_EMPTY`, writes to `ub_buf.output_accum`, and signals `CrossCoreFlags::UBUF_O_ACCUM_FULL`
            - VF reads from `ub_buf.output_accum`, write result to `ub_buf.output_accum`
            - MTE3 reads from `ub_buf.output_accum`, and signals `CrossCoreFlags::UBUF_O_ACCUM_EMPTY` after the copy is finished

            If the current q token have triggered O rescale before, then:
            - FixPipe waits for `CrossCoreFlags::UBUF_O_ACCUM_EMPTY` (must consume this flag because VECTOR core always sets it)
            - FixPipe waits for `CrossCoreFlags::UBUF_O_FRAG_EMPTY`, writes to `ub_buf.cur_output_frag`, and signals `CrossCoreFlags::UBUF_O_FRAG_FULL`
            - VF reads from `ub_buf.cur_output_frag` and `ub_buf.output_accum`, write result to `ub_buf.output_accum`, and signals `CrossCoreFlags::UBUF_O_FRAG_EMPTY`
            - MTE3 reads from `ub_buf.output_accum`, and signals `CrossCoreFlags::UBUF_O_ACCUM_EMPTY` after the copy is finished
            */
                if (partial_copy_out_stage_idx == 0) {
                    #pragma unroll 1
                    for (uint32_t o_frag_idx = 0; o_frag_idx < NUM_OUTPUT_FRAGS - 1; ++o_frag_idx) {
                        uint32_t cur_o_frag_buf_idx = o_frag_idx % NUM_OUTPUT_FRAG_BUFS;
                        get_buf(PIPE_V, VectorCoreBufIDs::O_ACCUM + o_frag_idx, false);
                        if (have_previous_output_accum) {
                            AscendC::CrossCoreWaitFlag<4, PIPE_V>(CrossCoreFlags::UBUF_O_FRAG_FULL+cur_o_frag_buf_idx);
                            if constexpr (SWA) output_stage0<true>(ub_buf, o_frag_idx, cur_o_frag_buf_idx, args.job_idx);
                            else emit_output_vf<true,false>(ub_buf, o_frag_idx, cur_o_frag_buf_idx, args.job_idx);
                            AscendC::CrossCoreSetFlag<4, PIPE_V>(CrossCoreFlags::UBUF_O_FRAG_EMPTY+cur_o_frag_buf_idx);
                        } else {
                            AscendC::CrossCoreWaitFlag<4, PIPE_V>(CrossCoreFlags::UBUF_O_ACCUM_FULL+o_frag_idx);
                            if constexpr (SWA) output_stage0<false>(ub_buf, o_frag_idx, cur_o_frag_buf_idx, args.job_idx);
                            else emit_output_vf<false,false>(ub_buf, o_frag_idx, cur_o_frag_buf_idx, args.job_idx);
                        }
                        rls_buf(PIPE_V, VectorCoreBufIDs::O_ACCUM + o_frag_idx, false);
                    }

                } else if (partial_copy_out_stage_idx == 1) {



                    get_buf(PIPE_V, VectorCoreBufIDs::O_ACCUM + 3, false);
                    if (have_previous_output_accum) {
                        AscendC::CrossCoreWaitFlag<4, PIPE_V>(CrossCoreFlags::UBUF_O_FRAG_FULL+(NUM_OUTPUT_FRAGS-1)%NUM_OUTPUT_FRAG_BUFS);
                        if constexpr (SWA) output_stage1<true>(ub_buf, args.job_idx, args.job_idx%NUM_ROPE_COS_SIN_BUFS);
                        else emit_output_vf<true,true>(ub_buf, 3, 3%NUM_OUTPUT_FRAG_BUFS, args.job_idx);
                        AscendC::CrossCoreSetFlag<4, PIPE_V>(CrossCoreFlags::UBUF_O_FRAG_EMPTY+(NUM_OUTPUT_FRAGS-1)%NUM_OUTPUT_FRAG_BUFS);
                    } else {
                        AscendC::CrossCoreWaitFlag<4, PIPE_V>(CrossCoreFlags::UBUF_O_ACCUM_FULL+(NUM_OUTPUT_FRAGS-1));
                        if constexpr (SWA) output_stage1<false>(ub_buf, args.job_idx, args.job_idx%NUM_ROPE_COS_SIN_BUFS);
                        else emit_output_vf<false,true>(ub_buf, 3, 3%NUM_OUTPUT_FRAG_BUFS, args.job_idx);
                    }
                    if(args.batch_or_s_q_idx + NUM_ROPE_COS_SIN_BUFS * workers < params.b) set_flag(PIPE_V, PIPE_MTE2, event_t(VectorCoreFlags::ROPE_COS_SIN_BUF_EMPTY + args.job_idx % NUM_ROPE_COS_SIN_BUFS));
                    rls_buf(PIPE_V, VectorCoreBufIDs::O_ACCUM + 3, false);


                } else {
                    #pragma unroll
                    for (uint32_t i = 0; i < NUM_OUTPUT_FRAGS; ++i) {
                        get_buf(PIPE_V, VectorCoreBufIDs::O_ACCUM + i, false);
                    }

                    if constexpr (SWA) prefill_stage2(ub_buf,args.job_idx);
                    else output_stage2(ub_buf);

                    #pragma unroll
                    for (uint32_t i = 0; i < NUM_OUTPUT_FRAGS; ++i) {
                        rls_buf(PIPE_V, VectorCoreBufIDs::O_ACCUM + i, false);
                    }

                    if (num_this_subblock_valid_heads != 0) {
                        #pragma unroll
                        for (uint32_t i = 0; i < NUM_OUTPUT_FRAGS; ++i) {
                            get_buf(PIPE_MTE3, VectorCoreBufIDs::O_ACCUM + i, false);
                        }

                        // Layout of params.scales: [s_q][D_VO/SCALE_GRAN/4][heads][4]
                        asc_copy_ub2gm_align(
                            (__gm__ uint8_t*)(params.scales)
                                + (uint64_t)args.batch_or_s_q_idx * (H_Q * D_VO / SCALE_GRAN)
                                + (uint64_t)this_subblock_start_head_idx * 4,
                            ub_buf.o_scale_factors,
                            NUM_OUTPUT_FRAGS,
                            num_this_subblock_valid_heads * (OUTPUT_FRAG_D_VO / SCALE_GRAN),
                            asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,    // Use LV because we're going to transpose it later
                            H_Q * (OUTPUT_FRAG_D_VO / SCALE_GRAN),
                            MMA_M_PER_V * (OUTPUT_FRAG_D_VO / SCALE_GRAN)
                        );


                        asc_set_ub2gm_loop_size(NUM_OUTPUT_FRAGS, 1);
                        asc_set_ub2gm_loop1_stride(MMA_M_PER_V * OUTPUT_FRAG_D_VO, OUTPUT_FRAG_D_VO);
                        asc_copy_ub2gm_align(
                            (__gm__ uint8_t*)(params.payload + (uint64_t)args.batch_or_s_q_idx * (H_Q * D_VO)
                                + this_subblock_start_head_idx * D_VO),
                            (__ubuf__ uint8_t*)(ub_buf.output_accum[0]),
                            num_this_subblock_valid_heads,
                            OUTPUT_FRAG_D_VO,
                            asc_store_l2_cache_mode::NOTALLOC_CLEAN,
                            D_VO,
                            OUTPUT_FRAG_D_VO
                        );
                        asc_set_ub2gm_loop_size(1, 1);

                        #pragma unroll
                        for (uint32_t i = 0; i < NUM_OUTPUT_FRAGS; ++i) {
                            rls_buf(PIPE_MTE3, VectorCoreBufIDs::O_ACCUM + i, false);
                        }
                        #pragma unroll
                        for (uint32_t i = 0; i < NUM_OUTPUT_FRAGS; ++i) {
                            // Must release CrossCoreFlags::UBUF_O_ACCUM_EMPTY + 0 after all MTE3 copies are finished (instead of the first MTE3) because all FP8 resides in `ub.output_accum[0]`
                            AscendC::CrossCoreSetFlag<4, PIPE_MTE3>(CrossCoreFlags::UBUF_O_ACCUM_EMPTY + i);
                        }
                    } else {
                        #pragma unroll
                        for (uint32_t i = 0; i < NUM_OUTPUT_FRAGS; ++i) {
                            AscendC::CrossCoreSetFlag<4, PIPE_V>(CrossCoreFlags::UBUF_O_ACCUM_EMPTY + i);
                        }
                    }
                }
        };

        if constexpr (SWA) {
        clear_all_kv_bufs();
        // Two window tiles per query make job and block identity a function of tick.
        // Issue the next index VF between the previous tile's NZ push and softmax.
        const uint32_t nsteps = ((params.b - worker + workers-1) / workers) * 2u;
        for(uint32_t tick=0;tick<nsteps+7u;++tick) {
            #define ACTIVATE(off, func) { \
                const uint32_t g = tick-(7u-off); \
                if (g < nsteps) {const uint32_t job=g>>1; \
                    OuterLoopArgs ja={job,worker+job*workers,2u,128u,2u,0u}; \
                    func(ja, g & 1u); } }
            if constexpr (!IS_DECODE) {
                ACTIVATE(7, run_issue_index_fetch);
            }
            ACTIVATE(5, run_kv_nd2nz_and_push_to_cube);
            ACTIVATE(7, run_process_index);
            ACTIVATE(3, run_softmax);

            if constexpr (NUM_PARTIAL_COPY_OUT_STAGES >= 2) {
                ACTIVATE(1, run_o_copy_out);
            }

            ACTIVATE(0, run_o_copy_out);
            ACTIVATE(2, run_scale_o);
            ACTIVATE(2, run_o_copy_out);
            ACTIVATE(3, run_get_final_lse_and_denorm);
            ACTIVATE(4, run_q_rope);
            ACTIVATE(7, prefetch_trig);

            if constexpr (IS_DECODE) {
                ACTIVATE(7, run_issue_index_fetch);
            }


            // If we've just launched `run_process_index`, then we launch `issue_kv_gather` after `set_is_rescale_triggered_flag` because
            //  1) `run_process_index` is using VF, issuing `set_is_rescale_triggered_flag` now won't cause VF to be idle
            //  2) `run_issue_kv_gather` must wait for `run_process_index`. If we launch `set_is_rescale_triggered_flag` after `issue_kv_gather`, the scalar core must wait for `process_index` to complete which cause cube core to be idle
            bool issue_kv_gather_later = tick < nsteps && (tick & 1u) == 0;
            if (issue_kv_gather_later) {
                ACTIVATE(3, run_set_is_rescale_triggered_flag);
            }
            ACTIVATE(7, run_issue_kv_gather);
            if (!issue_kv_gather_later) {
                ACTIVATE(3, run_set_is_rescale_triggered_flag);
            }

            #undef ACTIVATE
        }
        } else {
        static constexpr uint32_t INVALID_ITEM_KV_BLOCK_IDX = 0xffffffffu;
        struct SystolicArrayItem {
            uint32_t kv_block_idx;
            OuterLoopArgs args;
        };

        static constexpr uint32_t SYSTOLIC_ARR_DEPTH = 8;
        SystolicArrayItem systolic_arr_items[SYSTOLIC_ARR_DEPTH];
        uint32_t systolic_array_head = 0u;
        auto systolic_arr_init = [&]() __aicore__ {
            #pragma unroll
            for (uint32_t i = 0; i < SYSTOLIC_ARR_DEPTH; ++i)
                systolic_arr_items[i].kv_block_idx = INVALID_ITEM_KV_BLOCK_IDX;
        };

        auto systolic_arr_shift_and_push = [&](const SystolicArrayItem &new_item) __aicore__ {
            systolic_arr_items[systolic_array_head] = new_item;
            advance_ring<SYSTOLIC_ARR_DEPTH>(systolic_array_head);
        };

        auto systolic_arr_activate = [&]() __aicore__ {
            #define GET_SYSTOLIC_ARR_ITEM_WITH_OFFSET(offset) (systolic_arr_items[((offset)+systolic_array_head)%SYSTOLIC_ARR_DEPTH])
            #define ACTIVATE(offset, func) \
                if (GET_SYSTOLIC_ARR_ITEM_WITH_OFFSET(offset).kv_block_idx != INVALID_ITEM_KV_BLOCK_IDX) {\
                    /*asc_sync_pipe(PIPE_ALL); if (get_block_idx() == 0 && subblock_idx == 0) printf("%d %s (%d, %d)\n", offset, #func, GET_SYSTOLIC_ARR_ITEM_WITH_OFFSET(offset).args.batch_or_s_q_idx, GET_SYSTOLIC_ARR_ITEM_WITH_OFFSET(offset).kv_block_idx);*/ \
                    func(GET_SYSTOLIC_ARR_ITEM_WITH_OFFSET(offset).args, GET_SYSTOLIC_ARR_ITEM_WITH_OFFSET(offset).kv_block_idx); \
                }

            if constexpr (!IS_DECODE) {
                ACTIVATE(7, run_issue_index_fetch);
            }
            ACTIVATE(5, run_kv_nd2nz_and_push_to_cube);
            if constexpr (!IS_DECODE) { ACTIVATE(7, run_process_index); }
            ACTIVATE(3, run_softmax);

            if constexpr (NUM_PARTIAL_COPY_OUT_STAGES >= 2) {
                ACTIVATE(1, run_o_copy_out);
            }

            ACTIVATE(0, run_o_copy_out);
            ACTIVATE(2, run_scale_o);
            ACTIVATE(2, run_o_copy_out);
            ACTIVATE(3, run_get_final_lse_and_denorm);
            ACTIVATE(4, run_q_rope);

            if constexpr (IS_DECODE) {
                ACTIVATE(7, run_issue_index_fetch);
            }
            ACTIVATE(7, prefetch_trig);
            if constexpr (IS_DECODE) { ACTIVATE(7, run_process_index); }

            // If we've just launched `run_process_index`, then we launch `issue_kv_gather` after `set_is_rescale_triggered_flag` because
            //  1) `run_process_index` is using VF, issuing `set_is_rescale_triggered_flag` now won't cause VF to be idle
            //  2) `run_issue_kv_gather` must wait for `run_process_index`. If we launch `set_is_rescale_triggered_flag` after `issue_kv_gather`, the scalar core must wait for `process_index` to complete which cause cube core to be idle
            bool issue_kv_gather_later = GET_SYSTOLIC_ARR_ITEM_WITH_OFFSET(7).kv_block_idx != INVALID_ITEM_KV_BLOCK_IDX && GET_SYSTOLIC_ARR_ITEM_WITH_OFFSET(7).kv_block_idx % (INDEX_BLOCK_SIZE / B_TOPK) == 0;
            if (issue_kv_gather_later) {
                ACTIVATE(3, run_set_is_rescale_triggered_flag);
            }
            ACTIVATE(7, run_issue_kv_gather);
            if (!issue_kv_gather_later) {
                ACTIVATE(3, run_set_is_rescale_triggered_flag);
            }

            #undef ACTIVATE
        };

        systolic_arr_init();

        OuterLoopArgs cur_job = get_first_job();

        // Clear the K/V gather buffers: gathers that are skipped (both indices of a pair
        // invalid) must leave zeros behind, otherwise the SV MMA may compute 0 * stale
        // (possibly NaN/Inf) values, which poison the O accumulator
        clear_all_kv_bufs();

        bool is_draining = false;
        // We fuse the main loop and the draining loop together to reduce code size and avoid icache miss
        while (true) {
            #pragma unroll 1
            for (uint32_t k = 0; k < (is_draining ? SYSTOLIC_ARR_DEPTH - 1 : cur_job.num_topk_blocks); ++k) {
                systolic_arr_shift_and_push(SystolicArrayItem{is_draining ? INVALID_ITEM_KV_BLOCK_IDX : k, cur_job});
                systolic_arr_activate();
            }
            if (is_draining)
                break;
            cur_job = get_next_job(cur_job);
            if (!cur_job.is_valid()) {
                is_draining = true;
            }
        }

        }
        AscendC::CrossCoreWaitFlag<4, PIPE_MTE3>(CrossCoreFlags::L1_S_EMPTY);
        for (uint32_t i=0; i<NUM_L1_KV_BUFS; ++i)
            AscendC::CrossCoreWaitFlag<4, PIPE_MTE3>(CrossCoreFlags::L1_KV_BUF_EMPTY+i);
    } else {
        // CUBE Core
        __ca__ bf16* l0a_buf = (__ca__ bf16*)0;
        __cb__ bf16* l0b_buf = (__cb__ bf16*)0;
        __cc__ float* l0c_out_buf = (__cc__ float*)0;
        __cc__ float* l0c_p_buf = l0c_out_buf + MMA_M*D_VO;

        uint64_t q_nz_params = uint64_t(1)
                             | (uint64_t(1) << 16)
                             | (uint64_t(MMA_M_PER_V) << 32);
        asc_set_gm2l1_nz_para(q_nz_params);
        asc_set_l0c2gm_nz2nd(1u, 0u, 0u);
        asc_set_l3d_rpt_b(1<<16);
        int64_t pc = asc_get_program_counter() & 0xFFFFFFFFFFFF;
        asc_icache_preload(reinterpret_cast<void *>(pc), 16);    // 16 = 32K (AIC's icache size) / 2K

        cross_core_set_flag_2aiv<PIPE_S>(CrossCoreFlags::L1_S_EMPTY);
        #pragma unroll
        for (uint32_t i = 0; i < NUM_L1_KV_BUFS; ++i)
            cross_core_set_flag_2aiv<PIPE_S>(CrossCoreFlags::L1_KV_BUF_EMPTY+i);
        #pragma unroll
        for (uint32_t i = 0; i < NUM_L1_Q_BUFS; ++i)
            set_flag(PIPE_MTE1, PIPE_MTE2, event_t(CubeCoreFlags::L1_Q_EMPTY+i));

        auto run_load_q = [&](const OuterLoopArgs &args) __aicore__ {
            // Load Q
            uint32_t q_l1_buf_idx = args.job_idx % NUM_L1_Q_BUFS;
            wait_flag(PIPE_MTE1, PIPE_MTE2, event_t(CubeCoreFlags::L1_Q_EMPTY+q_l1_buf_idx));
            __gm__ bf16* q_base;
            if constexpr (IS_DECODE) {
                q_base = params.q + (uint64_t)args.batch_or_s_q_idx * params.stride_q_b;
            } else {
                q_base = params.q + (uint64_t)args.batch_or_s_q_idx * params.stride_q_b;
            }
            q_base += (uint64_t)this_ai_core_start_head_idx * params.stride_q_h_q;
            uint32_t num_valid_q_heads_part0 = min(H_Q_PER_AI_CORE, MMA_M_PER_V);
            uint32_t num_valid_q_heads_part1 = max((int)H_Q_PER_AI_CORE-(int)MMA_M_PER_V, 0);
            asc_copy_gm2l1_nd2nz(
                l1_q_buf_lo + q_l1_buf_idx * (MMA_M_PER_V * D_QK),
                q_base,
                params.stride_q_h_q * sizeof(bf16),
                (uint32_t)LD_L2CacheType::L2_CACHE_HINT_NOTALLOC_CLEAN,
                num_valid_q_heads_part0,
                D_QK,
                0u,
                false
            );
            asc_copy_gm2l1_nd2nz(
                l1_q_buf_hi + q_l1_buf_idx * (MMA_M_PER_V * D_QK),
                q_base + (uint64_t)(MMA_M_PER_V) * params.stride_q_h_q,
                params.stride_q_h_q * sizeof(bf16),
                (uint32_t)LD_L2CacheType::L2_CACHE_HINT_NOTALLOC_CLEAN,
                num_valid_q_heads_part1,
                D_QK,
                0u,
                false
            );
            set_flag(PIPE_MTE2, PIPE_MTE1, event_t(CubeCoreFlags::L1_Q_FULL+q_l1_buf_idx));
        };

        uint32_t cur_qk_gemm_l0a_buf_idx = 0u; // self-incremental
        uint32_t cur_qk_gemm_kv_l1_buf_idx = 0u;
        auto run_qk_gemm = [&](const OuterLoopArgs &args, uint32_t kv_block_idx) __aicore__ {
            // asc_sync_pipe(PIPE_ALL); if (get_block_idx() == 0) printf("QK %d, %d\n", args.batch_or_s_q_idx, kv_block_idx);
            // Pipelined: Load Q to L0A, load K to L0B, issue MMA
            bool is_first_block = kv_block_idx == 0;
            asc_set_mmad_direction_m();
            uint32_t kv_l1_buf_idx = cur_qk_gemm_kv_l1_buf_idx;
            advance_ring<NUM_L1_KV_BUFS>(cur_qk_gemm_kv_l1_buf_idx);
            uint32_t q_l1_buf_idx = args.job_idx % NUM_L1_Q_BUFS;
            if (is_first_block) {
                wait_flag(PIPE_MTE2, PIPE_MTE1, event_t(CubeCoreFlags::L1_Q_FULL+q_l1_buf_idx));
            }
            if (is_first_block) {
                auto offset = q_l1_buf_idx * MMA_M_PER_V * D_QK + MMA_M_PER_V * (D_QK - 64);
                asc_copy_l12ub(ub_buf.query_tail, l1_q_buf_lo + offset, 0, 1, MMA_M_PER_V * 64 * sizeof(bf16) / 32, 0, 0);
                asc_copy_l12ub(ub_buf.query_tail, l1_q_buf_hi + offset, 1, 1, MMA_M_PER_V * 64 * sizeof(bf16) / 32, 0, 0);
                cross_core_set_flag_2aiv<PIPE_MTE1>(CrossCoreFlags::UBUF_Q_FRAG_FULL);
            }

            #pragma unroll
            for (uint32_t tile_idx = 0; tile_idx < D_QK / L12L0_TILE_SIZE; ++tile_idx) {
                bool is_last_tile = tile_idx+1 == D_QK / L12L0_TILE_SIZE;

                // Load K to L0B
                uint32_t kv_l0b_buf_idx = tile_idx;
                if (tile_idx == 0) {
                    cross_core_wait_flag_2aiv<PIPE_MTE1>(CrossCoreFlags::L1_KV_BUF_FULL+kv_l1_buf_idx);
                }
                get_buf(PIPE_MTE1, CubeCoreBufIDs::L0B_BUF+kv_l0b_buf_idx, false);
                asc_copy_l12l0b(
                    l0b_buf + kv_l0b_buf_idx*(B_TOPK*L12L0_TILE_SIZE),
                    l1_gathered_kv_buf_lo + kv_l1_buf_idx*(B_TOPK_PER_V*D_QK),
                    0, tile_idx*(L12L0_TILE_SIZE/FRACTAL_W),
                    B_TOPK_PER_V / FRACTAL_H, L12L0_TILE_SIZE / FRACTAL_W,
                    B_TOPK_PER_V / FRACTAL_H, B_TOPK / FRACTAL_H
                );
                asc_copy_l12l0b(
                    l0b_buf + kv_l0b_buf_idx*(B_TOPK*L12L0_TILE_SIZE) + B_TOPK_PER_V*FRACTAL_H,
                    l1_gathered_kv_buf_hi + kv_l1_buf_idx*(B_TOPK_PER_V*D_QK),
                    0, tile_idx*(L12L0_TILE_SIZE/FRACTAL_W),
                    B_TOPK_PER_V / FRACTAL_H, L12L0_TILE_SIZE / FRACTAL_W,
                    B_TOPK_PER_V / FRACTAL_H, B_TOPK / FRACTAL_H
                );
                rls_buf(PIPE_MTE1, CubeCoreBufIDs::L0B_BUF+kv_l0b_buf_idx, false);

                // Load Q to L0B
                uint32_t q_l0a_buf_idx = cur_qk_gemm_l0a_buf_idx;
                advance_ring<NUM_L0A_BUFS>(cur_qk_gemm_l0a_buf_idx);

                if (is_first_block && is_last_tile)
                    cross_core_wait_flag_2aiv<PIPE_MTE1>(CrossCoreFlags::L1_Q_ROPE_FRAG_FULL);
                get_buf(PIPE_MTE1, CubeCoreBufIDs::L0A_BUF+q_l0a_buf_idx, false);
                asc_copy_l12l0a(
                    l0a_buf + q_l0a_buf_idx * (MMA_M * L12L0_TILE_SIZE),
                    l1_q_buf_lo + q_l1_buf_idx * (MMA_M_PER_V * D_QK),
                    0, tile_idx * (L12L0_TILE_SIZE/FRACTAL_W),
                    MMA_M_PER_V / FRACTAL_H, L12L0_TILE_SIZE / FRACTAL_W,
                    MMA_M_PER_V / FRACTAL_H, MMA_M / FRACTAL_H
                );
                asc_copy_l12l0a(
                    l0a_buf + q_l0a_buf_idx * (MMA_M * L12L0_TILE_SIZE) + MMA_M_PER_V * FRACTAL_W,
                    l1_q_buf_hi + q_l1_buf_idx * (MMA_M_PER_V * D_QK),
                    0, tile_idx * (L12L0_TILE_SIZE/FRACTAL_W),
                    MMA_M_PER_V / FRACTAL_H, L12L0_TILE_SIZE / FRACTAL_W,
                    MMA_M_PER_V / FRACTAL_H, MMA_M / FRACTAL_H
                );
                rls_buf(PIPE_MTE1, CubeCoreBufIDs::L0A_BUF+q_l0a_buf_idx, false);

                if (is_last_tile && kv_block_idx+1 == args.num_topk_blocks) {
                    set_flag(PIPE_MTE1, PIPE_MTE2, event_t(CubeCoreFlags::L1_Q_EMPTY+q_l1_buf_idx));
                }

                // Issue QK^T MMA
                get_buf(PIPE_M, CubeCoreBufIDs::L0A_BUF+q_l0a_buf_idx, false);
                get_buf(PIPE_M, CubeCoreBufIDs::L0B_BUF+kv_l0b_buf_idx, false);
                asc_mmad(
                    l0c_p_buf,
                    l0a_buf + q_l0a_buf_idx * (MMA_M * L12L0_TILE_SIZE),
                    l0b_buf + kv_l0b_buf_idx * (B_TOPK * L12L0_TILE_SIZE),
                    MMA_M, L12L0_TILE_SIZE, B_TOPK,
                    is_last_tile ? 3 : 2,
                    true, false, tile_idx == 0
                );
                rls_buf(PIPE_M, CubeCoreBufIDs::L0A_BUF+q_l0a_buf_idx, false);
                rls_buf(PIPE_M, CubeCoreBufIDs::L0B_BUF+kv_l0b_buf_idx, false);
            }

            cross_core_wait_flag_2aiv<PIPE_FIX>(CrossCoreFlags::UBUF_P_EMPTY);
            asc_copy_l0c2ub(
                ub_buf.p,
                l0c_p_buf,
                B_TOPK,
                MMA_M,
                MMA_M_PER_V * 16,
                MMA_M,
                /*dual_dst_ctl=*/ 1,
                false,
                0,
                /*unit_flag_ctl=*/ 3,
                0, 0, false,
                /*NZ2ND_en=*/ false,
                0, 0, 0, 0, 0, 0, 0, 0
            );
            cross_core_set_flag_2aiv<PIPE_FIX>(CrossCoreFlags::UBUF_P_FULL);
        };

        // Number of times this token's O has been copied out so far
        uint32_t cur_sv_gemm_o_copy_out_cnt = 0u;
        uint32_t cur_sv_gemm_kv_l1_buf_idx = 0u;
        auto run_sv_gemm = [&](const OuterLoopArgs &args, uint32_t kv_block_idx) __aicore__ {
            // asc_sync_pipe(PIPE_ALL); if (get_block_idx() == 0) printf("SV %d, %d\n", args.batch_or_s_q_idx, kv_block_idx);
            bool is_last_block = kv_block_idx+1 == args.num_topk_blocks;

            auto trigger_o_copy_out = [&]<bool IS_LAST_BLOCK>() __aicore__ {
                /*
                Synchronization:
                - last SV in the current req -> out copy-out -> the first SV in the next req: synchronize by unit_flag
                - others: by L0C_O_FULL / L0C_O_EMPTY
                */
                uint32_t unit_flag = IS_LAST_BLOCK ? 3 : 0;
                if constexpr (not IS_LAST_BLOCK) {
                    set_flag(PIPE_M, PIPE_FIX, event_t(CubeCoreFlags::L0C_O_FULL));
                    wait_flag(PIPE_M, PIPE_FIX, event_t(CubeCoreFlags::L0C_O_FULL));
                }
                static_assert(D_VO % OUTPUT_FRAG_D_VO == 0);
                bool should_save_to_output_accum = IS_LAST_BLOCK && cur_sv_gemm_o_copy_out_cnt == 0;
                #pragma unroll
                for (uint32_t i = 0; i < D_VO / OUTPUT_FRAG_D_VO; ++i) {
                    uint32_t cur_o_frag_buf_idx = i % NUM_OUTPUT_FRAG_BUFS;
                    if constexpr (IS_LAST_BLOCK) {
                        cross_core_wait_flag_2aiv<PIPE_FIX>(CrossCoreFlags::UBUF_O_ACCUM_EMPTY+i);
                    }
                    if (!should_save_to_output_accum) {
                        cross_core_wait_flag_2aiv<PIPE_FIX>(CrossCoreFlags::UBUF_O_FRAG_EMPTY+cur_o_frag_buf_idx);
                    }
                    __ubuf__ float* cur_o_dst_ptr;
                    if (should_save_to_output_accum) {
                        cur_o_dst_ptr = ub_buf.output_accum[i];
                    } else {
                        cur_o_dst_ptr = ub_buf.cur_output_frag[cur_o_frag_buf_idx][0];
                    }
                    asc_copy_l0c2ub(
                        cur_o_dst_ptr,
                        l0c_out_buf + i * (MMA_M * OUTPUT_FRAG_D_VO),
                        OUTPUT_FRAG_D_VO,
                        MMA_M,
                        /*loop_dst_stride=*/ OUTPUT_FRAG_D_VO,
                        /*loop_src_stride=*/ MMA_M,
                        /*dual_dst_ctl=*/ 1,
                        false, 0,
                        /*unit_flag_ctl=*/ unit_flag,
                        0, 0, false,
                        /*NZ2ND_en=*/ true,
                        0, 0, 0, 0, 0, 0, 0, 0
                    );
                    cross_core_set_flag_2aiv<PIPE_FIX>(should_save_to_output_accum ? CrossCoreFlags::UBUF_O_ACCUM_FULL+i : CrossCoreFlags::UBUF_O_FRAG_FULL+cur_o_frag_buf_idx);
                }
                if constexpr (not IS_LAST_BLOCK) {
                    set_flag(PIPE_FIX, PIPE_M, event_t(CubeCoreFlags::L0C_O_EMPTY));
                    wait_flag(PIPE_FIX, PIPE_M, event_t(CubeCoreFlags::L0C_O_EMPTY));
                }
            };

            // Pipelined: Load V to L0B (w/ transpose), and issue MMA
            asc_set_mmad_direction_n();
            uint32_t kv_l1_buf_idx = cur_sv_gemm_kv_l1_buf_idx;
            advance_ring<NUM_L1_KV_BUFS>(cur_sv_gemm_kv_l1_buf_idx);
            uint32_t s_l0a_buf_idx = cur_qk_gemm_l0a_buf_idx;
            __ca__ bf16* s_l0a_buf_ptr = l0a_buf + s_l0a_buf_idx * (MMA_M * L12L0_TILE_SIZE);
            bool should_trigger_o_copy_out_before_mma;  // Will be postponed until we've issued copy for KV[0] and S, since it relies on SS_BUFFER_FULL_V2C and blocks scalar core

            #pragma unroll
            for (uint32_t tile_idx = 0; tile_idx < D_QK / L12L0_TILE_SIZE; ++tile_idx) {
                // Load V to L0B
                uint32_t kv_l0b_buf_idx = tile_idx;
                bool is_last_tile = tile_idx+1 == D_QK / L12L0_TILE_SIZE;
                get_buf(PIPE_MTE1, CubeCoreBufIDs::L0B_BUF+kv_l0b_buf_idx, false);
                asc_copy_l12l0b_transpose(
                    l0b_buf + kv_l0b_buf_idx * (B_TOPK * L12L0_TILE_SIZE),
                    l1_gathered_kv_buf_lo + kv_l1_buf_idx*(B_TOPK_PER_V*D_QK),
                    0, tile_idx*(L12L0_TILE_SIZE/FRACTAL_W),
                    B_TOPK_PER_V / FRACTAL_H, L12L0_TILE_SIZE / FRACTAL_W,
                    B_TOPK_PER_V / FRACTAL_H, L12L0_TILE_SIZE / FRACTAL_H
                );
                asc_copy_l12l0b_transpose(
                    l0b_buf + kv_l0b_buf_idx * (B_TOPK * L12L0_TILE_SIZE) + B_TOPK_PER_V * L12L0_TILE_SIZE,
                    l1_gathered_kv_buf_hi + kv_l1_buf_idx*(B_TOPK_PER_V*D_QK),
                    0, tile_idx*(L12L0_TILE_SIZE/FRACTAL_W),
                    B_TOPK_PER_V / FRACTAL_H, L12L0_TILE_SIZE / FRACTAL_W,
                    B_TOPK_PER_V / FRACTAL_H, L12L0_TILE_SIZE / FRACTAL_H
                );
                rls_buf(PIPE_MTE1, CubeCoreBufIDs::L0B_BUF+kv_l0b_buf_idx, false);
                if (is_last_tile) {
                    cross_core_set_flag_2aiv<PIPE_MTE1>(CrossCoreFlags::L1_KV_BUF_EMPTY+kv_l1_buf_idx);
                }

                if (tile_idx == 0) {
                    // Load S to L0A
                    cross_core_wait_flag_2aiv<PIPE_MTE1>(CrossCoreFlags::L1_S_FULL);
                    advance_ring<NUM_L0A_BUFS>(cur_qk_gemm_l0a_buf_idx);
                    get_buf(PIPE_MTE1, CubeCoreBufIDs::L0A_BUF+s_l0a_buf_idx, false);
                    asc_copy_l12l0a(
                        s_l0a_buf_ptr,
                        l1_s_buf,
                        0, 0,
                        MMA_M / FRACTAL_H, B_TOPK / FRACTAL_W,
                        MMA_M / FRACTAL_H, MMA_M / FRACTAL_H
                    );
                    rls_buf(PIPE_MTE1, CubeCoreBufIDs::L0A_BUF+s_l0a_buf_idx, false);
                    cross_core_set_flag_2aiv<PIPE_MTE1>(CrossCoreFlags::L1_S_EMPTY);
                    get_buf(PIPE_M, CubeCoreBufIDs::L0A_BUF+s_l0a_buf_idx, false);

                    // Read ss buf, and decide whether to copy back the current o_accumulator before MMA
                    if (kv_block_idx > 0) {
                        auto ssbuf_ptr = ss_buf.is_rescale_triggered[args.job_idx%8][kv_block_idx%8];
                        cross_core_wait_flag_2aiv<PIPE_S>(CrossCoreFlags::SS_BUFFER_FULL_V2C);
                        cross_core_set_flag_2aiv<PIPE_S>(CrossCoreFlags::SS_BUFFER_FULL_C2V);
                        uint64_t is_rescale_triggered = *(volatile __ssbuf__ uint64_t*)ssbuf_ptr;
                        should_trigger_o_copy_out_before_mma = is_rescale_triggered > 0;   // Trigger o copy out when at least one VECTOR Core requires rescaling
                        if (should_trigger_o_copy_out_before_mma) {
                            trigger_o_copy_out.template operator()<false>();
                            cur_sv_gemm_o_copy_out_cnt += 1;
                        }
                    } else {
                        should_trigger_o_copy_out_before_mma = false;
                        cur_sv_gemm_o_copy_out_cnt = 0;   // New token: nothing has been flushed yet
                    }
                }

                // Issue SV MMA
                uint32_t unit_flag = is_last_block ? 3 : (kv_block_idx == 0 ? 2 : 0);
                get_buf(PIPE_M, CubeCoreBufIDs::L0B_BUF+kv_l0b_buf_idx, false);
                asc_mmad(
                    l0c_out_buf + tile_idx * (MMA_M * L12L0_TILE_SIZE),
                    s_l0a_buf_ptr,
                    l0b_buf + kv_l0b_buf_idx * (B_TOPK * L12L0_TILE_SIZE),
                    MMA_M, B_TOPK, L12L0_TILE_SIZE,
                    unit_flag,
                    true, false,
                    kv_block_idx == 0 || should_trigger_o_copy_out_before_mma  // Drop the last value when this block is the first block or the previous block is copied out
                );
                rls_buf(PIPE_M, CubeCoreBufIDs::L0B_BUF+kv_l0b_buf_idx, false);
            }
            rls_buf(PIPE_M, CubeCoreBufIDs::L0A_BUF+s_l0a_buf_idx, false);

            if (is_last_block) {
                trigger_o_copy_out.template operator()<true>();
            }
        };

        OuterLoopArgs cur_job = get_first_job();
        run_load_q(cur_job);
        run_qk_gemm(cur_job, 0);
        do {
            OuterLoopArgs nxt_job = get_next_job(cur_job);
            if (nxt_job.is_valid()) {
                run_load_q(nxt_job);
            }
            for (uint32_t k = 0; k+1 < cur_job.num_topk_blocks; ++k) {
                run_qk_gemm(cur_job, k+1);
                run_sv_gemm(cur_job, k);
            }
            if (nxt_job.is_valid()) {
                run_qk_gemm(nxt_job, 0);
            }
            run_sv_gemm(cur_job, cur_job.num_topk_blocks-1);
            cur_job = nxt_job;
        } while (cur_job.is_valid());
        cross_core_wait_flag_2aiv<PIPE_FIX>(CrossCoreFlags::UBUF_P_EMPTY);
        for (uint32_t i=0; i<NUM_OUTPUT_FRAG_BUFS; ++i)
            cross_core_wait_flag_2aiv<PIPE_FIX>(CrossCoreFlags::UBUF_O_FRAG_EMPTY+i);
        for (uint32_t i=0; i<NUM_OUTPUT_FRAGS; ++i)
            cross_core_wait_flag_2aiv<PIPE_FIX>(CrossCoreFlags::UBUF_O_ACCUM_EMPTY+i);
        for (uint32_t i=0; i<NUM_L1_Q_BUFS; ++i)
            wait_flag(PIPE_MTE1, PIPE_MTE2, event_t(CubeCoreFlags::L1_Q_EMPTY+i));

    }
}

}  // namespace flashmla

namespace flashmla {
template<class T>
__aicore__ inline __gm__ T* base(__gm__ int64_t* args, int id) {
    auto desc = reinterpret_cast<__gm__ Tensor*>(args[id]);
    return reinterpret_cast<__gm__ T*>(desc->buffer.addr) + desc->start_offset;
}
__aicore__ inline uint32_t pitch(__gm__ int64_t* args, int id) {
    return reinterpret_cast<__gm__ Tensor*>(args[id])->strides[0];
}
}
// PyPTO/Simpler task ABI. Model slot indices are already physical rows.
extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
    using namespace flashmla;
    Params p{};
    // The common prefix is identical for both extern declarations. Decode receives
    // paged packed KV (rank 4); prefill receives a single BF16 row table (rank 2).
    const auto* kv = reinterpret_cast<__gm__ Tensor*>(args[3]);
    const bool packed = kv->ndims == 4;
    p.b = args[packed ? 10 : 8];
    uint32_t worker = get_block_idx(args), workers = get_block_num(args);
    p.payload = base<uint8_t>(args, 0);
    p.q = base<bf16>(args, 1);
    p.attn_sink = base<float>(args, 2);
    p.kv = packed ? reinterpret_cast<__gm__ bf16*>(base<uint8_t>(args, 3)) : base<bf16>(args, 3);
    p.indices = base<int>(args, 4);
    p.scales = base<uint8_t>(args, 5);
    p.cos = base<float>(args, 6);
    p.sin = base<float>(args, 7);
    p.rows = packed ? kv->shapes[0] * kv->shapes[1] : kv->shapes[0];
    p.topk = reinterpret_cast<__gm__ Tensor*>(args[4])->shapes[1];
    p.padded = reinterpret_cast<__gm__ Tensor*>(args[0])->shapes[0];
    p.stride_indices_b = pitch(args, 4);
    if (packed && args[11] != 0) {
        const auto* extra = reinterpret_cast<__gm__ Tensor*>(args[8]);
        p.extra_topk = args[11];
        p.extra_kv = reinterpret_cast<__gm__ bf16*>(base<uint8_t>(args, 8));
        p.extra_indices = base<int>(args, 9);
        p.extra_rows = extra->shapes[0] * extra->shapes[1];
        p.stride_extra_indices_b = pitch(args, 9);
    }
    p.stride_q_b = pitch(args, 1);
    p.stride_o_b = pitch(args, 0);
    p.stride_q_h_q = 512;
    p.sm_scale = 0.04419417382415922f;
    uint64_t saved_ctrl = get_ctrl();
    // Native launches initialize these SPRs; a model task inherits the state
    // of its predecessor. Establish only the state used by these transfers.
    set_atomic_none();
#if defined(__DAV_CUBE__)
    set_padding(0);
    set_loop_size_outtol1((1ul << 21) | 1ul);
#elif defined(__DAV_VEC__)
    set_mask_norm();
    set_vector_mask(-1, -1);
#endif
    if (worker < p.b) {
        if (packed) Kernel<true>::run(p, worker, workers, get_sub_block_id(args));
        else if (p.topk==128 && !p.topk_length) Kernel<false,true>::run(p, worker, workers, get_sub_block_id(args));
        else Kernel<false>::run(p, worker, workers, get_sub_block_id(args));
    }
    pipe_barrier(PIPE_ALL);
#if defined(__DAV_VEC__)
    output::pad(p, worker, workers, get_sub_block_id(args));
    pipe_barrier(PIPE_ALL);
#endif
    set_ctrl(saved_ctrl);
}
