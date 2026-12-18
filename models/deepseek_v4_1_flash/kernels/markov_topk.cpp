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
// AICore's text-only loader rejects allocated .rodata sections; disable
// device-side assert strings from asc_assert.h when compiling for AICore.
#if defined(__CCE_AICORE__) && !defined(NDEBUG)
#define NDEBUG
#endif

#include "tensor.h"
#include "intrinsic.h"
#include <cstdint>
#include <c_api/asc_simd.h>
#include <c_api/cache_ctrl/cache_ctrl.h>

static __aicore__ void markov_topk_dispatch(__gm__ int64_t* args);

extern "C" __aicore__ __attribute__((section(".text"))) void kernel_entry(__gm__ int64_t* args) {
    markov_topk_dispatch(args);
}

// Adapted from DeepSelect e90f113014a2b8ad49082ecc4829c4511b1e9c13.

// Copyright (c) 2025 DeepSeek (DeepSelect).
// SPDX-License-Identifier: MIT
// Adapted from DeepSelect e90f113014a2b8ad49082ecc4829c4511b1e9c13.

#include <cstdint>



namespace topk_select_ascend_fp32 {

// Compile-time knobs of the fp32 kernel: one kernel instantiation per combination.
// `SORTED_INDEX` and `SORTED_VALUE` are mutually exclusive (the API rejects both at once).
struct Config {
    uint32_t MAX_TOPK;
    bool SORTED_INDEX;
    bool SORTED_VALUE;
    bool OUT_IDX_INT64;  // Output index type: false = int32, true = int64
};



}  // namespace topk_select_ascend_fp32

#include <cstdint>

#include <acl/acl.h>
#include <adv_api/sort/sort.h>
#include <c_api/asc_simd.h>
#include <kernel_operator.h>


// Copyright (c) 2025 DeepSeek (DeepSelect).
// SPDX-License-Identifier: MIT
// Adapted from DeepSelect e90f113014a2b8ad49082ecc4829c4511b1e9c13.

#include <bit>
#include <cstddef>
#include <cstdint>
#include <type_traits>


#include <kernel_operator.h>

template <typename T1, typename T2>
__aicore__ constexpr auto ceil_div(T1 a, T2 b) -> decltype(a + b) {
    return (a + b - 1) / b;
}

template <typename T1, typename T2>
__aicore__ constexpr auto aligned(T1 a, T2 b) -> decltype(a + b) {
    return ceil_div(a, b) * b;
}

namespace topk_select_ascend_fp32 {
inline constexpr uint32_t MAX_VOCAB_SIZE = 2 * 1024 * 1024;

inline constexpr uint32_t VEC_BYTES = 256;
inline constexpr uint32_t NUM_FP32_PER_VEC = VEC_BYTES / sizeof(float);  // 64 lanes
inline constexpr uint32_t NUM_U8_PER_VEC = VEC_BYTES;                    // 256 lanes
// One byte-histogram round consumes four fp32 vectors, i.e. 256 elements, one byte each.
inline constexpr uint32_t HIST_ELEMS_PER_ROUND = NUM_U8_PER_VEC;  // 256

inline constexpr uint32_t TOPK_UB_LIMIT_BYTES = 248 * 1024;
inline constexpr uint32_t VST_VLD_ALIGN_BYTES = 32;
inline constexpr uint32_t VST_VLD_ALIGN_ELEMENTS = VST_VLD_ALIGN_BYTES / sizeof(float);
// Padding after the candidate region: it lets the compacted filtered-count store
// round up to a whole vector and makes the rebuild scan's over-read safe.
inline constexpr uint32_t TOPK_COMPACT_PADDING = 256;
inline constexpr uint32_t TOPK_HISTOGRAM_BINS = 256;
// Bytes of fp32 payload per radix pass; the monotone key is 32 bit, so four passes cover it.
inline constexpr uint32_t RADIX_PASSES = 4;
// AscendC::Sort's merge path (used for sorted_value) only accepts a count that is a multiple of
// 32; the radix path has no such requirement.
inline constexpr uint32_t SORT_ELEMENT_ALIGN = 32;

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
// Algorithm parameters: one AlgoConfig per topk tier
// ---------------------------------------------------------------------------
// Same family as the Ascend bf16 kernel (see csrc/ascend_kernels/bf16/config.h for the
// full walkthrough of the permutation / warmup / streaming / rebuild structure) and as the
// CUDA fp32 kernel (csrc/cuda_kernels/v3_fp32/topk_select.cuh). The differences are:
//  * a candidate is an 8 B pair {fp32 value, u32 real row index}, and the index is materialized
//    when the value is appended (the CUDA pair layout), so no deferred index reconstruction;
//  * the bf16 kernel's two 8-bit radix passes become four, because an fp32 key is 32 bit wide.
//
// Algorithm outline:
// 1. Split the row into pages of SHUFFLE_PAGE_SIZE elements and visit them in a pseudo-random
//    order, so that the warmup sample is not biased by adversarial value distributions.
// 2. The first NUM_WARMUP_PAGES visited pages are the sample; radix selection on them yields
//    the k-th largest value as `threshold`.
// 3. Scan the remaining pages in blocks of BLOCK_SIZE elements, appending the values
//    > threshold to the candidate buffer. When the candidate count exceeds
//    MAX_TOPK + FILTERED_CAPACITY, run radix selection again to tighten `threshold` and compact
//    the buffer back to exactly k candidates.
//
// FILTERED_CAPACITY and WARMUP_PAGES are starting points borrowed from the CUDA fp32 tuning
// (reconstruct_threshold = 4096) and from the bf16 kernel; they are not yet profiled for
// fp32 on Ascend. The hard constraints are the static_asserts in Kernel and the UB budget:
// the candidate region costs 2 * (MAX_TOPK + BLOCK_SIZE + FILTERED_CAPACITY + padding) * 4 B.
struct AlgoConfig {
    uint32_t MAX_TOPK;           // Must equal Config::MAX_TOPK
    uint32_t FILTERED_CAPACITY;  // Rebuild when candidates exceed MAX_TOPK + this
    uint32_t WARMUP_PAGES;       // Pages sampled before the streaming scan starts
    uint32_t NUM_STAGES;         // Software-pipeline depth of the input staging
    uint32_t BLOCK_SIZE;         // Elements loaded per streaming iteration
    uint32_t SHUFFLE_PAGE_SIZE;  // Elements per scan page (must be a power of two)
};

inline constexpr AlgoConfig ALGO_512 = {
    .MAX_TOPK = 512, .FILTERED_CAPACITY = 4096, .WARMUP_PAGES = 2,
    .NUM_STAGES = 3, .BLOCK_SIZE = 8 * 1024, .SHUFFLE_PAGE_SIZE = 2 * 1024};
inline constexpr AlgoConfig ALGO_1024 = {
    .MAX_TOPK = 1024, .FILTERED_CAPACITY = 4096, .WARMUP_PAGES = 3,
    .NUM_STAGES = 3, .BLOCK_SIZE = 8 * 1024, .SHUFFLE_PAGE_SIZE = 2 * 1024};
inline constexpr AlgoConfig ALGO_4096 = {
    .MAX_TOPK = 4096, .FILTERED_CAPACITY = 3072, .WARMUP_PAGES = 4,
    .NUM_STAGES = 3, .BLOCK_SIZE = 8 * 1024, .SHUFFLE_PAGE_SIZE = 2 * 1024};

template <const Config& CONFIG>
inline constexpr AlgoConfig ALGO_CONFIG =
    CONFIG.MAX_TOPK <= 512 ? ALGO_512 : CONFIG.MAX_TOPK <= 1024 ? ALGO_1024 : ALGO_4096;

// Per-row runtime arguments of one kernel launch. Defined in kernel_body.h because
// its pointer members need the device-only `__gm__` qualifier.
struct RowArgs;

template <const Config& CONFIG>
struct Kernel {
    // ================= 1. Compile-time knobs (from CONFIG) =================
    static constexpr uint32_t MAX_TOPK = CONFIG.MAX_TOPK;
    static constexpr bool SORTED_INDEX = CONFIG.SORTED_INDEX;
    static constexpr bool SORTED_VALUE = CONFIG.SORTED_VALUE;
    static constexpr bool OUT_IDX_INT64 = CONFIG.OUT_IDX_INT64;
    static_assert(MAX_TOPK == 512 || MAX_TOPK == 1024 || MAX_TOPK == 4096,
                  "MAX_TOPK must be one of 512 / 1024 / 4096");
    static_assert(!(SORTED_INDEX && SORTED_VALUE), "sorting by index and by value are exclusive");

    // Output index type of this tier. Everything inside the kernel (candidate indices, Sort, the
    // offset) stays 32 bit; only the final GM store differs, see `store_index`.
    using OutIdxT = std::conditional_t<OUT_IDX_INT64, int64_t, int32_t>;

    // ================= 2. Algorithm parameters (from ALGO_CONFIG) =================
    static constexpr AlgoConfig ALGO = ALGO_CONFIG<CONFIG>;
    static_assert(ALGO.MAX_TOPK == MAX_TOPK, "the algorithm variant does not match CONFIG.MAX_TOPK");
    static constexpr uint32_t FILTERED_CAPACITY = ALGO.FILTERED_CAPACITY;
    static constexpr uint32_t NUM_WARMUP_PAGES = ALGO.WARMUP_PAGES;
    static constexpr uint32_t NUM_STAGES = ALGO.NUM_STAGES;
    static constexpr uint32_t BLOCK_SIZE = ALGO.BLOCK_SIZE;
    static constexpr uint32_t SHUFFLE_PAGE_SIZE = ALGO.SHUFFLE_PAGE_SIZE;
    static constexpr uint32_t SHUFFLE_PAGE_SIZE_BITS = __builtin_ctz(SHUFFLE_PAGE_SIZE);

    // ================= 3. Structural constraints =================
    static constexpr uint32_t PAGES_PER_BLOCK = BLOCK_SIZE / SHUFFLE_PAGE_SIZE;
    static constexpr uint32_t MAX_SHUFFLE_PAGES = ceil_div(MAX_VOCAB_SIZE, SHUFFLE_PAGE_SIZE);
    // Page-map ids: warmup takes [0, NUM_WARMUP_PAGES) and the block-aligned scan pages start at
    // PAGES_PER_BLOCK, so the last id is num_pages - NUM_WARMUP_PAGES + PAGES_PER_BLOCK - 1.
    // The map holds physical page start offsets as u32 so that the append step can index it with
    // u32 values; it is rounded up to whole vectors to keep the following metadata aligned.
    static constexpr uint32_t SHUFFLE_PAGE_CAPACITY =
        aligned(MAX_SHUFFLE_PAGES - NUM_WARMUP_PAGES + PAGES_PER_BLOCK, VST_VLD_ALIGN_ELEMENTS);
    static_assert((SHUFFLE_PAGE_CAPACITY * sizeof(uint32_t)) % VST_VLD_ALIGN_BYTES == 0,
                  "the page map must be vector sized to keep the following metadata aligned");
    static_assert(NUM_WARMUP_PAGES > 0 && NUM_STAGES > 0);
    // The warmup slots and the first block's slots share one page map: warmup occupies
    // [0, NUM_WARMUP_PAGES) while the first stable block starts at PAGES_PER_BLOCK. A config with
    // more warmup pages than pages per block would overlap them and silently produce wrong
    // indices, so the relation is asserted instead of documented.
    static_assert(NUM_WARMUP_PAGES <= PAGES_PER_BLOCK,
                  "warmup pages must fit in front of the first stable block's page-map slots");
    static_assert(NUM_STAGES <= 8, "num_stages exceeds the available event IDs");
    static_assert(NUM_WARMUP_PAGES * SHUFFLE_PAGE_SIZE - 128 >= MAX_TOPK,
                  "warmup pages cannot hold top-k candidates");
    static_assert(BLOCK_SIZE % SHUFFLE_PAGE_SIZE == 0,
                  "block size must contain whole shuffle pages");
    static_assert((SHUFFLE_PAGE_SIZE & (SHUFFLE_PAGE_SIZE - 1)) == 0,
                  "shuffle page size must be a power of two");
    static_assert(SHUFFLE_PAGE_SIZE % NUM_FP32_PER_VEC == 0,
                  "streaming page lengths must be vector-sized (the scan loop has no tail mask)");
    static_assert((uint64_t(1) << 16) % BLOCK_SIZE == 0,
                  "BLOCK_SIZE must divide 64K so a block's virtual page ids stay block aligned");
    static_assert(uint64_t(SHUFFLE_PAGE_CAPACITY) * SHUFFLE_PAGE_SIZE <= (uint64_t(1) << 32),
                  "page offsets cannot reconstruct uint32 indices");
    static_assert(TOPK_COMPACT_PADDING >= VST_VLD_ALIGN_ELEMENTS,
                  "compact padding must cover filtered-count alignment");

    // ================= 4. Element / byte counts of each region =================
    static constexpr uint32_t WARMUP_ELEMENTS = NUM_WARMUP_PAGES * SHUFFLE_PAGE_SIZE;
    static constexpr uint32_t WARMUP_BYTES = WARMUP_ELEMENTS * sizeof(float);

    // Candidate region: k selected + at most one new block + filtered capacity, plus the padding
    // that lets the filtered-count store round up to a whole vector. A candidate is a value and
    // its index, so the region is two arrays of CANDIDATE_ELEMENTS.
    static constexpr uint32_t CANDIDATE_CAPACITY = MAX_TOPK + BLOCK_SIZE + FILTERED_CAPACITY;
    static constexpr uint32_t CANDIDATE_ELEMENTS = CANDIDATE_CAPACITY + TOPK_COMPACT_PADDING;
    static constexpr uint32_t CANDIDATE_ARRAY_BYTES = CANDIDATE_ELEMENTS * sizeof(float);
    static constexpr uint32_t CANDIDATE_BYTES = 2 * CANDIDATE_ARRAY_BYTES;
    static_assert(CANDIDATE_ARRAY_BYTES % VST_VLD_ALIGN_BYTES == 0,
                  "candidate arrays must be 32B aligned");

    static constexpr uint32_t INPUT_BYTES = NUM_STAGES * BLOCK_SIZE * sizeof(float);
    static constexpr uint32_t HISTOGRAM_BYTES = TOPK_HISTOGRAM_BINS * sizeof(uint16_t);
    static constexpr uint32_t THRESHOLD_BYTES = VST_VLD_ALIGN_BYTES;
    static constexpr uint32_t THRESHOLD_ELEMENTS = THRESHOLD_BYTES / sizeof(float);
    static constexpr uint32_t STATE_BYTES = VST_VLD_ALIGN_BYTES + 64 * sizeof(uint32_t);
    static constexpr uint32_t TEMPORARY_POSITION_BYTES =
        aligned(MAX_TOPK * sizeof(uint32_t), VST_VLD_ALIGN_BYTES);
    static constexpr uint32_t TEMPORARY_POSITION_ELEMENTS =
        TEMPORARY_POSITION_BYTES / sizeof(uint32_t);
    static constexpr uint32_t SHUFFLE_PAGE_ID_BYTES = SHUFFLE_PAGE_CAPACITY * sizeof(uint32_t);

    // ================= 5. Layout of the metadata block and of the input staging =================
    static constexpr uint32_t METADATA_END =
        CANDIDATE_BYTES + 2 * HISTOGRAM_BYTES + THRESHOLD_BYTES + STATE_BYTES +
        TEMPORARY_POSITION_BYTES + SHUFFLE_PAGE_ID_BYTES;
    static constexpr uint32_t INPUT_OFFSET = METADATA_END;
    static constexpr uint32_t UB_END = INPUT_OFFSET + INPUT_BYTES;
    static_assert(INPUT_OFFSET % VST_VLD_ALIGN_BYTES == 0, "input staging must be 32B aligned");

    // ================= 6. Sort workspace (aliased onto the input staging) =================
    // The two output modes use different AscendC::Sort paths (see the sort block in run):
    //  * sorted_index sorts the int32 row indices with the 4-pass LSD radix path, which returns a
    //    permutation; a second gather turns that into the sorted indices. Its temporary needs
    //    512 + 15 * AlignUp(count, 32) bytes.
    //  * sorted_value sorts the fp32 values with the merge path, which needs a 32-aligned count and
    //    a buffer for the interleaved (value, index) pairs, i.e. two arrays of SORT_COUNT elements.
    //    It returns the sorted indices directly and has no scatter, which makes it about twice as
    //    fast at this scale; its temporary only needs 8 * SORT_COUNT bytes.
    static constexpr uint32_t SORT_COUNT = aligned(MAX_TOPK, SORT_ELEMENT_ALIGN);
    static constexpr uint32_t SORT_VALUE_ELEMENTS = SORTED_VALUE ? 2 * SORT_COUNT : MAX_TOPK;
    static constexpr uint32_t SORT_INDEX_ELEMENTS = SORTED_VALUE ? SORT_COUNT : MAX_TOPK;
    static constexpr uint32_t SORT_ARRAY0_BYTES = SORT_VALUE_ELEMENTS * sizeof(float);
    static constexpr uint32_t SORT_ARRAY1_BYTES = SORT_INDEX_ELEMENTS * sizeof(uint32_t);
    static constexpr uint32_t SORT_TEMPORARY_BYTES = SORTED_VALUE ? 8 * SORT_COUNT : 512 + 15 * MAX_TOPK;
    static constexpr uint32_t SORT_WORKSPACE_BYTES =
        SORT_ARRAY0_BYTES + SORT_ARRAY1_BYTES + SORT_TEMPORARY_BYTES;

    // ================= 7. Unified-buffer memory plan =================
    // A lens over raw UB: the base address is modelled as 0, so a member's byte offset *is* its UB
    // address (`(Ub*)0` is used by the driver). Field declaration order below == address order, and
    // the plan must never contain a pointer (the vector frontend would treat it as UB payload).
    struct alignas(VST_VLD_ALIGN_BYTES) UnifiedBufferMemoryPlan {
        static_assert(sizeof(float) == sizeof(uint32_t), "UB plan assumes a 4-byte value type");

        // ---- nested types ----
        // State that must survive across radix rebuilds. `_pad0` puts `nan_lane_count` at +32 so
        // that it can be read with one 32B-aligned load.
        struct State {
            uint32_t result_count;  // number of live candidates (read as result_count[0])
            uint8_t _pad0[VST_VLD_ALIGN_BYTES - sizeof(uint32_t)];
            uint32_t nan_lane_count;  // number of NaN values seen (only != 0 is tested)
            uint8_t _pad1[STATE_BYTES - VST_VLD_ALIGN_BYTES - sizeof(uint32_t)];
        };
        static_assert(sizeof(State) == STATE_BYTES, "state size must be frozen");

        // Input staging and the sort workspace are live in disjoint phases: every GM->UB load has
        // completed before the final index preparation / Sort runs.
        union Overlay {
            alignas(VST_VLD_ALIGN_BYTES) float input_staging[NUM_STAGES * BLOCK_SIZE];
            // Sort scratch. Both modes put their destination and their companion array at the
            // same two slots, which is why one member covers both:
            //  * sorted_index: [sorted indices][permutation], source is `candidate_index`;
            //  * sorted_value: [sorted values][source positions], source is `candidate_value`.
            struct Sort {
                alignas(VST_VLD_ALIGN_BYTES) float array0[SORT_VALUE_ELEMENTS];
                alignas(VST_VLD_ALIGN_BYTES) uint32_t array1[SORT_INDEX_ELEMENTS];
                alignas(VST_VLD_ALIGN_BYTES) uint8_t temporary[SORT_TEMPORARY_BYTES];
            } sort;
            Overlay() {}
        };
        static_assert(sizeof(Overlay) == INPUT_BYTES, "the overlay must be sized by the staging");

        // ---- members: declaration order == UB address order ----
        // Candidate fp32 values. The warmup sampler uses [0, WARMUP_ELEMENTS) of this same field;
        // after the warmup selection [0, k) holds the current top-k values.
        float candidate_value[CANDIDATE_ELEMENTS];
        // Real row index of each candidate (`output_idx_offset` is added when it is written out).
        uint32_t candidate_index[CANDIDATE_ELEMENTS];
        // Scratch byte histogram of passes 2..4 / AR counter scratch, rebuilt every round.
        uint16_t histogram[TOPK_HISTOGRAM_BINS];
        // Top-byte histogram of the descending key, accumulated over every value ever scanned;
        // survives rebuilds (append-only, clamped to k+1).
        uint16_t high_histogram[TOPK_HISTOGRAM_BINS];
        // Current threshold, raw fp32 bit pattern in lane 0 (broadcast when read).
        uint32_t threshold[THRESHOLD_ELEMENTS];
        // Result count / NaN count (see State).
        State state;
        // Positions of the selected candidates (u32 stream, length k).
        uint32_t temporary_position[TEMPORARY_POSITION_ELEMENTS];
        // Block-aligned virtual page id -> physical page start offset; valid from warmup on.
        uint32_t shuffle_page_ids[SHUFFLE_PAGE_CAPACITY];
        // Streaming input staging <-> final Sort workspace (see Overlay).
        alignas(VST_VLD_ALIGN_BYTES) Overlay overlay;

        // ---- byte offsets needed by AscendC::Sort ----
        // Sort() takes byte offsets into UB instead of field references.
        static constexpr uintptr_t SORT_ARRAY0_OFFSET = INPUT_OFFSET;
        static constexpr uintptr_t SORT_ARRAY1_OFFSET = SORT_ARRAY0_OFFSET + SORT_ARRAY0_BYTES;
        static constexpr uintptr_t SORT_TEMPORARY_OFFSET = SORT_ARRAY1_OFFSET + SORT_ARRAY1_BYTES;
        static constexpr uintptr_t SORT_END = SORT_TEMPORARY_OFFSET + SORT_TEMPORARY_BYTES;
    };

    using Ub = UnifiedBufferMemoryPlan;

    // ================= 8. Capacity limits of the plan =================
    static_assert(sizeof(Ub) == UB_END, "UB plan layout does not match the byte-count plan");
    static_assert(alignof(Ub) == VST_VLD_ALIGN_BYTES, "UB plan must be 32B aligned");
    static_assert(UB_END <= TOPK_UB_LIMIT_BYTES, "topk_select UB layout overflow");
    static_assert(SORT_WORKSPACE_BYTES <= INPUT_BYTES,
                  "sort workspace does not fit in the reused input staging");
    static_assert(Ub::SORT_END <= TOPK_UB_LIMIT_BYTES, "sort workspace exceeds UB capacity");
    static_assert(MAX_TOPK <= CANDIDATE_ELEMENTS, "top-k candidates must fit in the candidate region");
    static_assert(WARMUP_BYTES <= CANDIDATE_ARRAY_BYTES,
                  "warmup sampling must alias the candidate value array");
    static_assert(SORT_ARRAY0_BYTES % VST_VLD_ALIGN_BYTES == 0 &&
                      SORT_ARRAY1_BYTES % VST_VLD_ALIGN_BYTES == 0,
                  "sort arrays must be 32B aligned");
    // An int64 output needs eight bytes per index. Rather than reserving a second top-k sized
    // array in the plan, the widening writes into the Sort temporary buffer: it is dead once Sort
    // has produced its result and untouched by the tiers that do not sort, and it starts after the
    // sorted arrays, so it never overlaps the int32 source either.
    static constexpr uint32_t OUT_IDX_WIDEN_BYTES = MAX_TOPK * sizeof(int64_t);
    static_assert(!OUT_IDX_INT64 || OUT_IDX_WIDEN_BYTES <= SORT_TEMPORARY_BYTES,
                  "the int64 widening borrows the Sort temporary buffer");

    // ================= 9. Named event (flag) IDs of the vector-core driver =================
    // On dav-3510 an event ID is a 3-bit value (0..7) and the ID space is independent per
    // (src, dst) pipe pair, so every group below is a disjoint range on its own pipe pair.
    struct Flags {
        // V -> MTE2: the input stage buffer has been consumed and MTE2 may refill it.
        static constexpr uint32_t INPUT_STAGE_FREE_BASE = 0;  // [0, NUM_STAGES)
        // MTE2 -> V: stage data has landed. Warmup pages use a disjoint range on the same pipe pair.
        static constexpr uint32_t INPUT_STAGE_FULL_BASE = 0;  // [0, NUM_STAGES)
        static constexpr uint32_t WARMUP_PAGE_FULL_BASE = 4;  // [4, 4 + WARMUP_PAGES)
        // V -> MTE3: the output value/index block is ready.
        static constexpr uint32_t OUTPUT_READY = 0;
        // S -> V: the scalar core finished writing the page map (`shuffle_page_ids`) and the vector-side index materialization may now read it.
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
    // Every device function takes the UB plan as its first argument and scalars after it.
    template <bool IS_INITIALIZE>
    static __simd_callee__ void accumulate_nan_lane_count(__ubuf__ Ub& ub, __ubuf__ float* values,
                                                          uint32_t count);

    // Add one byte per element into the two halves of a 256-bin cumulative histogram:
    // `hist[i] += #{fed byte <= i}`. `IS_MSB` is radix pass 1: the fed byte is the top byte of the
    // descending key and every element counts. Otherwise the raw byte `BYTE_INDEX` (0 = least
    // significant) is fed, inverted on the negative lanes, and only elements whose higher bytes
    // equal `prefix_bits` count.
    template <bool IS_MSB, uint32_t BYTE_INDEX>
    static __simd_callee__ void accumulate_byte_histogram(vector_uint16_t& hist_low,
                                                          vector_uint16_t& hist_high,
                                                          __ubuf__ float* values, uint32_t count,
                                                          uint32_t prefix_bits, uint32_t prefix_mask,
                                                          bool negative);

    // Turn the compacted block-local positions of appended candidates into real row indices:
    // `index = page_start(pos >> SHUFFLE_PAGE_SIZE_BITS) + (pos % SHUFFLE_PAGE_SIZE)`.
    static __simd_callee__ void materialize_index(__ubuf__ Ub& ub, vector_uint32_t position,
                                                  uint32_t page_base, vector_uint32_t& index,
                                                  vector_bool mask);

    // Add `output_idx_offset` in place to the first `valid_count` candidate indices; the lanes
    // that hold the out-of-bounds fill value are left alone (see the oob rule in `topk_select`).
    static __simd_vf__ void prepare_index_vf(__ubuf__ Ub& ub, uint32_t count, uint32_t valid_count,
                                             int32_t output_idx_offset);

    static __simd_vf__ void fill_nan_sentinel_vf(__ubuf__ Ub& ub, __ubuf__ int32_t* destination,
                                                 uint32_t count);

    template <bool IS_INITIALIZE>
    static __simd_vf__ void build_high_histogram_vf(__ubuf__ Ub& ub, __ubuf__ float* values,
                                                     uint32_t count, uint32_t keep_count);

    // The warmup sample is loaded straight into `candidate_value` instead of being appended, so its
    // real row indices have to be materialized separately. The sample occupies positions
    // [0, count) of the buffer, which is the same as a scan block whose page base is 0.
    static __simd_vf__ void build_warmup_index_vf(__ubuf__ Ub& ub, uint32_t count);

    // sorted_index: reorder the values according to the Sort permutation, so that they line up
    // with the sorted indices (the permutation array is read and overwritten in place).
    static __simd_vf__ void get_sorted_value_vf(__ubuf__ Ub& ub, uint32_t topk);

    // sorted_value: fill [topk, SORT_COUNT) with -inf, so that the merge path's 32-aligned count
    // never brings a padded lane into the first k outputs.
    static __simd_vf__ void pad_sort_tail_vf(__ubuf__ Ub& ub, uint32_t topk,
                                             uint32_t sort_count);

    // sorted_value on a short row: only the valid elements are sorted, so the fill lanes from
    // [valid_count, topk) have to be restored in both output arrays afterwards.
    static __simd_vf__ void restore_short_row_fill_vf(__ubuf__ Ub& ub, uint32_t valid_count,
                                                      uint32_t topk, float value_oob_fill,
                                                      int32_t idx_oob_fill);

    /*
    This VF has three call sites:
    - During warmup, select the initial top-k candidates and establish the threshold.
    - In regular scan rounds, append values satisfying !(value <= threshold) to the filtered
      buffer, and reduce the buffer back to k candidates (updating the threshold) when it
      exceeds MAX_TOPK + FILTERED_CAPACITY.
    - On the last scan round, do the same and additionally finalize the selection.

    This deliberately selects every NaN so that it is retained and detected.
    */
    template <bool IS_WARMUP, bool IS_FINALIZE = false>
    static __simd_vf__ void select_candidates_vf(__ubuf__ Ub& ub, uint32_t keep_count,
                                                 uint32_t warmup_source_count,
                                                 uint32_t filter_source_count,
                                                 uint32_t filter_page_base, uint32_t filter_stage);

    template <bool RETURN_VALUE>
    static __simd_vf__ void prepare_short_row_vf(__ubuf__ Ub& ub, uint32_t valid_count,
                                                 uint32_t topk, float value_oob_fill,
                                                 int32_t idx_oob_fill);

    // Only instantiated for `OUT_IDX_INT64` tiers: sign extend `count` int32 indices into int64.
    static __simd_vf__ void widen_index_vf(__ubuf__ Ub& ub, __ubuf__ int32_t* source,
                                           __ubuf__ int64_t* destination, uint32_t count);

    // Scalar-side wrapper that emits the prepared int32 indices to the row's index output,
    // widening them first when the tier asks for int64 (see OUT_IDX_WIDEN_BYTES above). It owns
    // the V -> MTE3 barrier, because for int64 the copy has to wait for the widening VF.
    static __aicore__ void store_index(__ubuf__ Ub& ub, __ubuf__ int32_t* source,
                                       __gm__ void* destination, uint32_t count);

    // ================= 11. Driver (defined in kernel_body.h) =================
    // Shared UB-producing Top-K scan used by both `run` (GM store) and `run_to_ub` (fused sampling).
    static __aicore__ __attribute__((always_inline)) inline void scan_to_ub(const RowArgs& row);
    // The kernel entry point for one row.
    static __aicore__ __attribute__((always_inline)) inline void run(const RowArgs& row);
    static __aicore__ __attribute__((always_inline)) inline void run_to_ub(const RowArgs& row);
    static __aicore__ __attribute__((always_inline)) inline void merge_from_gm_to_ub(
        __gm__ float* shard_vals, __gm__ uint32_t* shard_ids,
        uint32_t total_cand, bool abort_when_nan_found);
};

}  // namespace topk_select_ascend_fp32
#include <pto/pto-inst.hpp>

using namespace AscendC;

namespace topk_select_ascend_fp32 {

template <typename T, int Max>
__aicore__ inline void pto_load_dynamic(__ubuf__ T* dst, __gm__ T* src, uint32_t count) {
    using Row = pto::Tile<pto::TileType::Vec, T, 1, Max, pto::BLayout::RowMajor, 1, -1>;
    using Shape = pto::Shape<1,1,1,1,pto::DYNAMIC>;
    using Stride = pto::Stride<pto::DYNAMIC,pto::DYNAMIC,pto::DYNAMIC,pto::DYNAMIC,1>;
    using G = pto::GlobalTensor<T,Shape,Stride,pto::Layout::ND>;
    Row tile(count); pto::TASSIGN(tile,reinterpret_cast<uint64_t>(dst));
    G g(src,Shape(1,1,1,1,count),Stride(count,count,count,count,1));
    pto::TLOAD<pto::TLoadL2Hint::NotAllocClean>(tile,g);
}
template <typename T, int Max>
__aicore__ inline void pto_store_dynamic(__gm__ T* dst, __ubuf__ T* src, uint32_t count) {
    using Row = pto::Tile<pto::TileType::Vec, T, 1, Max, pto::BLayout::RowMajor, 1, -1>;
    using Shape = pto::Shape<1,1,1,1,pto::DYNAMIC>;
    using Stride = pto::Stride<pto::DYNAMIC,pto::DYNAMIC,pto::DYNAMIC,pto::DYNAMIC,1>;
    using G = pto::GlobalTensor<T,Shape,Stride,pto::Layout::ND>;
    Row tile(count); pto::TASSIGN(tile,reinterpret_cast<uint64_t>(src));
    G g(dst,Shape(1,1,1,1,count),Stride(count,count,count,count,1));
    pto::TSTORE<pto::TStoreL2Hint::NormalFirstVictim>(g,tile);
}
template <typename T, int Max>
__aicore__ inline void pto_store_dynamic_notalloc(__gm__ T* dst, __ubuf__ T* src, uint32_t count) {
    using Row = pto::Tile<pto::TileType::Vec, T, 1, Max, pto::BLayout::RowMajor, 1, -1>;
    using Shape = pto::Shape<1,1,1,1,pto::DYNAMIC>;
    using Stride = pto::Stride<pto::DYNAMIC,pto::DYNAMIC,pto::DYNAMIC,pto::DYNAMIC,1>;
    using G = pto::GlobalTensor<T,Shape,Stride,pto::Layout::ND>;
    Row tile(count); pto::TASSIGN(tile,reinterpret_cast<uint64_t>(src));
    G g(dst,Shape(1,1,1,1,count),Stride(count,count,count,count,1));
    pto::TSTORE<pto::TStoreL2Hint::NotAllocClean>(g,tile);
}

// `Sort` needs the descending configuration as a compile-time template argument. The merge path
// natively sorts descending and has no scatter pass, so it is the cheaper choice for the fp32
// values; the radix path is kept for the int32 index sort, which the merge path does not accept.
inline constexpr SortConfig SORT_MERGE_DESCENDING{SortType::MERGE_SORT, /*isDescend=*/true};

// Pad the candidate buffer with -inf: it is below every real value, so no radix pass can
// select a padded lane. (A NaN bit pattern would be preferred by the total order on the
// negative side, and it would also have to be kept out of the NaN count.)
inline constexpr uint32_t VALUE_PADDING_BITS = 0xff800000u;

/*
Radix digits of an fp32 bit pattern.

The monotone key of an fp32 value is
    A(bits) = bits ^ (sign ? 0xffffffff : 0x80000000)      // ascending key
which orders -inf < ... < -0 < +0 < ... < +inf. The radix select only ever needs one byte
of the key at a time, and inside one pivot bucket every candidate has the same sign, so each
pass works on a raw byte plane with a single xor:

- pass 1 feeds the *descending* top byte D3 = 0xff - A3, i.e. `bits3 ^ (nonnegative ? 0x7f : 0)`,
  so that the cumulative histogram directly counts "#candidates whose bucket >= i", and
  `find_bucket` with rank k yields the bucket holding the k-th largest;
- passes 2..4 feed A_byte = `bits_byte ^ (negative ? 0xff : 0)`, so the cumulative histogram
  counts "#candidates in the pivot bucket whose byte <= i" and the rank has to be mirrored
  (`fold_radix_pass`).

The CUDA original of this decomposition is `compute_pivot_and_quota` in
csrc/cuda_kernels/v3_fp32/topk_select.cuh.
*/

// Split the two 16-bit halves of 256 elements into byte planes. One `asc_deintlv` on the u8 view
// of two u16 registers separates their even bytes (the low byte of every element) from their odd
// bytes (the high byte), so one instruction yields both planes of a 16-bit half.
__simd_callee__ inline void split_byte_planes(vector_uint8_t& low_byte, vector_uint8_t& high_byte,
                                              vector_uint16_t pair0, vector_uint16_t pair1) {
    asc_deintlv(low_byte, high_byte, reinterpret_cast<vector_uint8_t&>(pair0),
                reinterpret_cast<vector_uint8_t&>(pair1));
}

// Smallest bucket index whose cumulative histogram count reaches `rank`, broadcast to every
// lane: `bucket = min { i : hist[i] >= rank }`. `hist_low`/`hist_high` are the two 128-lane
// halves of the 256-bin histogram, in bin order.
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

// Broadcast `hist[bucket]` of a 256-bin cumulative histogram held in two 128-lane halves.
// `bucket` must be a broadcast register.
__simd_callee__ inline void histogram_lookup(vector_uint16_t& count, vector_uint16_t hist_low,
                                            vector_uint16_t hist_high, vector_uint16_t bucket) {
    vector_bool mask = asc_create_mask_b16(PAT_ALL);
    vector_bool in_low_half;
    asc_lt_scalar(in_low_half, bucket, uint16_t(128), mask);
    vector_uint16_t half, lane_mask, lane;
    asc_select(half, hist_low, hist_high, in_low_half);
    asc_duplicate_scalar(lane_mask, uint16_t(127), mask);
    asc_and(lane, bucket, lane_mask, mask);
    asc_gather(count, half, lane);
}

/*
Fold one radix refinement pass (radix passes 2..4) into the pivot state.

`hist_*` is the cumulative histogram of the pivot-prefix bucket's byte for this pass, `rank` is
the number of candidates still to be taken from the current prefix bucket counted from the
largest, and `prefix_bits` accumulates one raw byte per call until it holds the exact bit
pattern of the k-th largest value.

Two quantities come out of the pass:
- `greater_count` grows by the candidates this byte proves to be strictly above the bucket;
- `rank` is re-derived as `keep_count - greater_count`, i.e. the number of candidates still
  missing below the pivot. After the last pass it *is* the equal-element quota.
*/
__simd_callee__ inline void fold_radix_pass(__ubuf__ uint16_t* pivot_scratch,
                                            vector_uint16_t hist_low, vector_uint16_t hist_high,
                                            bool negative, uint16_t keep_count, uint32_t byte_shift,
                                            uint32_t& prefix_bits, vector_uint16_t& rank,
                                            vector_uint16_t& greater_count) {
    vector_bool mask = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t bucket_count, keep, low_rank, bucket, pivot_count, delta, raw_byte;
    asc_duplicate_scalar(keep, keep_count, mask);
    // hist[255] = number of candidates that share the pivot prefix, i.e. the bucket size.
    asc_duplicate_highest(bucket_count, hist_high, mask);
    // The low bytes are histogrammed as ascending keys, so the rank counted from the largest
    // becomes a rank counted from the smallest inside the pivot bucket.
    asc_sub(low_rank, bucket_count, rank, mask);
    asc_add_scalar(low_rank, low_rank, uint16_t(1), mask);
    find_bucket(bucket, hist_low, hist_high, low_rank);
    histogram_lookup(pivot_count, hist_low, hist_high, bucket);
    asc_sub(delta, bucket_count, pivot_count, mask);
    asc_add(greater_count, greater_count, delta, mask);
    asc_sub(rank, keep, greater_count, mask);
    // `bucket` is the ascending byte key; undo the negative-lane inversion to get the raw byte.
    vector_uint16_t negative_flip;
    asc_duplicate_scalar(negative_flip, static_cast<uint16_t>(negative ? 0xff : 0x00), mask);
    asc_xor(raw_byte, bucket, negative_flip, mask);
    // The next pass takes the prefix as a scalar, so spill lane 0 and read it back. A
    // store->load barrier is enough: this is the same pattern as the AR-status read below.
    asc_storealign_1st(pivot_scratch, raw_byte);
    asc_mem_bar(VST_LD);
    prefix_bits |= static_cast<uint32_t>(pivot_scratch[0] & 0xff) << byte_shift;
}

// Per-row runtime arguments.
// `TopkSelectArgs` is row-agnostic. The per-row pointers and scalars are derived once in
// `run_topk_select_row()` and passed down as one value instead of nine parameters.
struct RowArgs {
    __gm__ float* row_in;
    __gm__ float* row_out_value;
    __gm__ void* row_out_index;  // int32 or int64, decided by Config::OUT_IDX_INT64
    int32_t output_idx_offset;  // already read from args.output_idx_offset; 0 if absent
    uint32_t valid_len;
    uint32_t topk;
    bool return_value;
    bool abort_when_nan_found;
    int32_t idx_oob_fill;
    float value_oob_fill;
};

/*
Count the lanes that contain a NaN in [values, values + count) and accumulate them into
`ub.state.nan_lane_count`. `count` may be any element count: the last vector is masked with
the remaining lanes.
*/
template <const Config& CONFIG>
template <bool IS_INITIALIZE>
__simd_callee__ void Kernel<CONFIG>::accumulate_nan_lane_count(__ubuf__ Ub& ub,
                                                               __ubuf__ float* values,
                                                               uint32_t count) {
    __ubuf__ uint32_t* nan_lane_count = &ub.state.nan_lane_count;
    vector_bool full_mask = asc_create_mask_b32(PAT_ALL);
    vector_bool acc_is_nan_mask = asc_create_mask_b32(PAT_ALLF);
    uint32_t remaining = count;
    auto* values_ptr = values;
    #pragma unroll 1
    for (uint32_t offset = 0; offset < count; offset += NUM_FP32_PER_VEC) {
        vector_bool active_mask = asc_update_mask_b32(remaining);
        vector_float value;
        asc_loadalign_postupdate(value, values_ptr, static_cast<int32_t>(NUM_FP32_PER_VEC));
        vector_bool is_nan_mask;
        asc_ne(is_nan_mask, value, value, active_mask);
        asc_or(acc_is_nan_mask, acc_is_nan_mask, is_nan_mask, full_mask);
    }
    vector_uint32_t nan_as_u32;
    asc_duplicate_scalar(nan_as_u32, uint32_t(1), acc_is_nan_mask);
    vector_uint32_t current_nan_lane_count;
    asc_reduce_sum(current_nan_lane_count, nan_as_u32, full_mask);
    if constexpr (!IS_INITIALIZE) {
        vector_uint32_t old_nan_lane_count;
        asc_loadalign(old_nan_lane_count, nan_lane_count);
        asc_add(current_nan_lane_count, current_nan_lane_count, old_nan_lane_count, full_mask);
    }
    asc_storealign_1st(nan_lane_count, current_nan_lane_count);
}

/*
Add one byte per element into the two halves of a 256-bin cumulative histogram, i.e.
`hist[i] += #{fed byte <= i}` (see the digit derivation at the top of this file).

`IS_MSB` is radix pass 1: the fed byte is the top byte of the descending key and every element
counts. Otherwise only the elements whose higher raw bytes equal the pivot prefix count, and
the fed byte is `BYTE_INDEX` inverted on the negative lanes.

The prefix comparison runs on the u8 byte planes rather than on whole 32-bit lanes because
`chistv2` takes a b8 mask (one bit per u8 lane); the planes are already available, so each
extra prefix byte costs one `asc_eq`.
*/
template <const Config& CONFIG>
template <bool IS_MSB, uint32_t BYTE_INDEX>
__simd_callee__ void Kernel<CONFIG>::accumulate_byte_histogram(
    vector_uint16_t& hist_low, vector_uint16_t& hist_high, __ubuf__ float* values, uint32_t count,
    uint32_t prefix_bits, uint32_t prefix_mask, bool negative) {
    static_assert(IS_MSB ? BYTE_INDEX == 3 : BYTE_INDEX < 3,
                  "pass 1 feeds the top byte, the refinement passes the lower ones");
    constexpr uint32_t DIGIT_BYTE = IS_MSB ? 3 : BYTE_INDEX;
    vector_bool mask_u8 = asc_create_mask_b8(PAT_ALL);

    // Per-lane sign flip, loop invariant. The prefix bytes are compared as scalars below.
    vector_uint8_t negative_flip, descending_flip;
    if constexpr (IS_MSB) {
        asc_duplicate_scalar(descending_flip, uint8_t(0x7f), mask_u8);
    } else {
        // Only the bytes above BYTE_INDEX take part in the comparison below, so the effective
        // prefix is the high part of `prefix_bits`.
        prefix_bits &= prefix_mask;
        asc_duplicate_scalar(negative_flip, static_cast<uint8_t>(negative ? 0xff : 0x00), mask_u8);
    }

    uint32_t remaining = count;
    const uint32_t rounds = ceil_div(count, HIST_ELEMS_PER_ROUND);
    auto* source = reinterpret_cast<__ubuf__ uint16_t*>(values);
    #pragma unroll 1
    for (uint32_t round = 0; round < rounds; ++round) {
        // 512 B per call: the low/high 16 bits of 128 fp32 elements each.
        vector_uint16_t low0, high0, low1, high1;
        asc_loadalign_deintlv_postupdate(low0, high0, source, static_cast<int32_t>(NUM_U8_PER_VEC));
        asc_loadalign_deintlv_postupdate(low1, high1, source, static_cast<int32_t>(NUM_U8_PER_VEC));

        // Both byte planes of the top half are needed by every pass, the bottom ones only by the
        // passes that compare or histogram a low byte.
        vector_uint8_t byte2, byte3;
        split_byte_planes(byte2, byte3, high0, high1);
        vector_uint8_t byte0, byte1;
        if constexpr (!IS_MSB && BYTE_INDEX < 2) {
            split_byte_planes(byte0, byte1, low0, low1);
        }

        vector_bool active = asc_update_mask_b8(remaining);
        vector_bool selected = active;
        if constexpr (!IS_MSB) {
            if constexpr (BYTE_INDEX < 3)
                asc_eq_scalar(selected, byte3, static_cast<uint8_t>(prefix_bits >> 24), selected);
            if constexpr (BYTE_INDEX < 2)
                asc_eq_scalar(selected, byte2, static_cast<uint8_t>(prefix_bits >> 16), selected);
            if constexpr (BYTE_INDEX < 1)
                asc_eq_scalar(selected, byte1, static_cast<uint8_t>(prefix_bits >> 8), selected);
        }

        vector_uint8_t digit;
        if constexpr (DIGIT_BYTE == 3) {
            digit = byte3;
        } else if constexpr (DIGIT_BYTE == 2) {
            digit = byte2;
        } else if constexpr (DIGIT_BYTE == 1) {
            digit = byte1;
        } else {
            digit = byte0;
        }
        if constexpr (IS_MSB) {
            // Non-negative lanes see 0x7f, negative lanes 0x00 (the descending top-byte key).
            vector_bool nonnegative;
            asc_ge_scalar(nonnegative, reinterpret_cast<vector_int8_t&>(digit), int8_t(0), mask_u8);
            // No asc_* C-API exposes MODE_MERGING for vxor; keep the raw intrinsic.
            vxor(digit, digit, descending_flip, nonnegative, MODE_MERGING);
        } else {
            asc_xor(digit, digit, negative_flip, mask_u8);
        }
        asc_cumulative_histogram_bin0(hist_low, digit, selected);
        asc_cumulative_histogram_bin1(hist_high, digit, selected);
    }
}

/*
Turn the block-local position of an appended candidate into its real row index:
    index = page_start(position >> SHUFFLE_PAGE_SIZE_BITS) + (position % SHUFFLE_PAGE_SIZE)
where `page_start` is the physical element offset of that page (see the page map in config.h).
`page_base` is the page-map slot the scanned block starts at.
*/
template <const Config& CONFIG>
__simd_callee__ void Kernel<CONFIG>::materialize_index(__ubuf__ Ub& ub, vector_uint32_t position,
                                                       uint32_t page_base, vector_uint32_t& index,
                                                       vector_bool mask) {
    __ubuf__ uint32_t* page_ids = ub.shuffle_page_ids + page_base;
    constexpr int16_t PAGE_BITS = SHUFFLE_PAGE_SIZE_BITS;
    vector_uint32_t page_in_block, page_offset, page_start;
    asc_shiftright_scalar(page_in_block, position, PAGE_BITS, mask);
    asc_shiftleft_scalar(page_offset, page_in_block, PAGE_BITS, mask);
    asc_sub(page_offset, position, page_offset, mask);
    asc_gather(page_start, page_ids, page_in_block, mask);
    asc_add(index, page_start, page_offset, mask);
}

// Add `output_idx_offset` to the first `valid_count` candidate indices. The out-of-bounds fill
// indices of a short row must keep their fill value, hence the masked add.
template <const Config& CONFIG>
__simd_vf__ void Kernel<CONFIG>::prepare_index_vf(__ubuf__ Ub& ub, uint32_t count,
                                                  uint32_t valid_count,
                                                  int32_t output_idx_offset) {
    vector_bool full_mask = asc_create_mask_b32(PAT_ALL);
    // The offset may be negative; adding its two's-complement pattern is the same operation as
    // the signed add the index deserves.
    const uint32_t offset = static_cast<uint32_t>(output_idx_offset);
    auto* index_in_ptr = ub.candidate_index;
    auto* index_out_ptr = ub.candidate_index;
    uint32_t remaining = count;
    uint32_t valid_remaining = valid_count;
    #pragma unroll 1
    for (uint32_t offset_elem = 0; offset_elem < count; offset_elem += NUM_FP32_PER_VEC) {
        vector_bool active = asc_update_mask_b32(remaining);
        vector_bool valid = asc_update_mask_b32(valid_remaining);
        vector_uint32_t current;
        asc_loadalign_postupdate(current, index_in_ptr, static_cast<int32_t>(NUM_FP32_PER_VEC));
        vector_uint32_t shifted;
        asc_add_scalar(shifted, current, offset, full_mask);
        asc_select(current, shifted, current, valid);
        asc_storealign_postupdate(index_out_ptr, current, static_cast<int32_t>(NUM_FP32_PER_VEC),
                                  active);
    }
}

// Write the NaN sentinel index into every output lane. Only used when NaNs were detected and
// the caller asked not to abort, so both this VF and the extra UB->GM copy are exception-path
// costs; the common path never runs them.
template <const Config& CONFIG>
__simd_vf__ void Kernel<CONFIG>::fill_nan_sentinel_vf(__ubuf__ Ub& ub, __ubuf__ int32_t* destination,
                                                      uint32_t count) {
    vector_int32_t sentinel;
    vector_bool mask = asc_create_mask_b32(PAT_ALL);
    asc_duplicate_scalar(sentinel, int32_t(0x3F3F3F3F), mask);
    uint32_t remaining = count;
    #pragma unroll 1
    for (uint32_t offset = 0; offset < count; offset += NUM_FP32_PER_VEC) {
        vector_bool active = asc_update_mask_b32(remaining);
        asc_storealign_postupdate(destination, sentinel, static_cast<int32_t>(NUM_FP32_PER_VEC),
                                  active);
    }
}

// Accumulate every value that has entered the buffer into the top-byte histogram without
// clearing it; on each rebuild only the newly added values are accumulated. The counters are
// clamped so that a stale (over-counted) entry can never push the pivot below the k-th value.
template <const Config& CONFIG>
template <bool IS_INITIALIZE>
__simd_vf__ void Kernel<CONFIG>::build_high_histogram_vf(__ubuf__ Ub& ub, __ubuf__ float* values,
                                                         uint32_t count, uint32_t keep_count) {
    __ubuf__ uint16_t* histogram = ub.high_histogram;
    vector_bool mask_u16 = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t hist_low, hist_high;
    if constexpr (IS_INITIALIZE) {
        asc_duplicate_scalar(hist_low, uint16_t(0), mask_u16);
        asc_duplicate_scalar(hist_high, uint16_t(0), mask_u16);
    } else {
        asc_loadalign(hist_low, histogram);
        asc_loadalign(hist_high, histogram, TOPK_HISTOGRAM_BINS / 2);
    }
    accumulate_byte_histogram<true, 3>(hist_low, hist_high, values, count, 0, 0, false);
    accumulate_nan_lane_count<IS_INITIALIZE>(ub, values, count);
    asc_min_scalar(hist_low, hist_low, static_cast<uint16_t>(keep_count + 1), mask_u16);
    asc_min_scalar(hist_high, hist_high, static_cast<uint16_t>(keep_count + 1), mask_u16);
    asc_storealign(histogram, hist_low, mask_u16);
    asc_storealign(histogram, hist_high, TOPK_HISTOGRAM_BINS / 2, mask_u16);
}

// The warmup sample is copied straight into `candidate_value` instead of being appended, so its
// real row indices have to be materialized once before the first radix rebuild. The sample sits
// at positions [0, count), which is exactly what a scan block with page base 0 looks like.
template <const Config& CONFIG>
__simd_vf__ void Kernel<CONFIG>::build_warmup_index_vf(__ubuf__ Ub& ub, uint32_t count) {
    vector_bool full_mask = asc_create_mask_b32(PAT_ALL);
    __ubuf__ uint32_t* index_out_ptr = ub.candidate_index;
    uint32_t remaining = count;
    vector_uint32_t position;
    asc_arange(reinterpret_cast<vector_int32_t&>(position), int32_t(0));
    #pragma unroll 1
    for (uint32_t offset = 0; offset < count; offset += NUM_FP32_PER_VEC) {
        vector_bool active = asc_update_mask_b32(remaining);
        vector_uint32_t index;
        materialize_index(ub, position, 0, index, active);
        asc_storealign_postupdate(index_out_ptr, index, static_cast<int32_t>(NUM_FP32_PER_VEC),
                                  active);
        asc_add_scalar(position, position, uint32_t(NUM_FP32_PER_VEC), full_mask);
    }
}

// Only instantiated for `SORTED_INDEX` tiers.
// Reorder the values according to the Sort permutation, so that they line up with the sorted
// indices. The permutation array is read and overwritten in place: each window is read before
// it is written, and no later window reads a position that an earlier one wrote.
template <const Config& CONFIG>
__simd_vf__ void Kernel<CONFIG>::get_sorted_value_vf(__ubuf__ Ub& ub, uint32_t topk) {
    __ubuf__ float* source_value = ub.candidate_value;
    auto* permutation = reinterpret_cast<__ubuf__ float*>(ub.overlay.sort.array1);
    auto* position_in_ptr = reinterpret_cast<__ubuf__ uint32_t*>(permutation);
    auto* value_out_ptr = permutation;
    uint32_t remaining = topk;
    #pragma unroll 1
    for (uint32_t offset = 0; offset < topk; offset += NUM_FP32_PER_VEC) {
        vector_bool active = asc_update_mask_b32(remaining);
        vector_uint32_t position;
        asc_loadalign_postupdate(position, position_in_ptr, static_cast<int32_t>(NUM_FP32_PER_VEC));
        vector_float value;
        asc_gather(value, source_value, position, active);
        asc_storealign_postupdate(value_out_ptr, value, static_cast<int32_t>(NUM_FP32_PER_VEC),
                                  active);
    }
}

// Only instantiated for `SORTED_VALUE` tiers. A short row sorts only its valid elements, so the
// lanes from `valid_count` to `topk` keep the fill values the short-row preparation wrote: they
// must be restored in the sorted output arrays, because the sort window carried -inf padding over
// part of that range.
template <const Config& CONFIG>
__simd_vf__ void Kernel<CONFIG>::restore_short_row_fill_vf(__ubuf__ Ub& ub, uint32_t valid_count,
                                                           uint32_t topk, float value_oob_fill,
                                                           int32_t idx_oob_fill) {
    vector_bool mask = asc_create_mask_b32(PAT_ALL);
    vector_uint32_t value_fill, index_fill;
    asc_duplicate_scalar(value_fill, reinterpret_cast<const uint32_t&>(value_oob_fill), mask);
    asc_duplicate_scalar(index_fill, static_cast<uint32_t>(idx_oob_fill), mask);
    constexpr int32_t STEP = static_cast<int32_t>(NUM_FP32_PER_VEC);
    // The window that holds `valid_count` starts at a 64-lane boundary, so the first store is
    // masked to keep the sorted elements intact; every following store fills a whole vector.
    const uint32_t start = valid_count & ~(NUM_FP32_PER_VEC - 1);
    uint32_t kept = valid_count - start;
    vector_bool kept_prefix = asc_update_mask_b32(kept);
    vector_bool beyond;
    asc_not(beyond, kept_prefix, mask);
    auto* value_ptr = reinterpret_cast<__ubuf__ uint32_t*>(ub.overlay.sort.array0) + start;
    auto* index_ptr = ub.overlay.sort.array1 + start;
    if (start < topk) {
        asc_storealign_postupdate(value_ptr, value_fill, STEP, beyond);
        asc_storealign_postupdate(index_ptr, index_fill, STEP, beyond);
    }
    // Both pointers advance in the store instruction itself, so the loop body is just two stores.
    for (uint32_t filled = start + NUM_FP32_PER_VEC; filled < topk; filled += NUM_FP32_PER_VEC) {
        asc_storealign_postupdate(value_ptr, value_fill, STEP, mask);
        asc_storealign_postupdate(index_ptr, index_fill, STEP, mask);
    }
}

// Only instantiated for `SORTED_VALUE` tiers. The merge sort path needs the element count to be a
// multiple of SORT_ELEMENT_ALIGN, so the lanes between topk and SORT_COUNT are filled with -inf:
// they sort behind every real value and never reach the first k outputs.
template <const Config& CONFIG>
__simd_vf__ void Kernel<CONFIG>::pad_sort_tail_vf(__ubuf__ Ub& ub, uint32_t topk,
                                                  uint32_t sort_count) {
    vector_bool mask = asc_create_mask_b32(PAT_ALL);
    vector_uint32_t padding;
    asc_duplicate_scalar(padding, VALUE_PADDING_BITS, mask);
    auto* value_ptr = reinterpret_cast<__ubuf__ uint32_t*>(ub.candidate_value);
    // The window that holds `topk` starts at a 64-lane boundary, so the store is masked to keep
    // the real candidates below `topk` intact.
    const uint32_t start = topk & ~(NUM_FP32_PER_VEC - 1);
    uint32_t kept = topk - start;
    vector_bool kept_prefix = asc_update_mask_b32(kept);
    vector_bool beyond;
    asc_not(beyond, kept_prefix, mask);
    if (start < sort_count) asc_storealign(value_ptr + start, padding, beyond);
    for (uint32_t offset = start + NUM_FP32_PER_VEC; offset < sort_count;
         offset += NUM_FP32_PER_VEC) {
        asc_storealign(value_ptr + offset, padding, mask);
    }
}

/*
This VF has three call sites:
- During warmup, select the initial top-k candidates and establish the threshold.
- In regular scan rounds, append the values above the threshold to the candidate buffer and
  reduce the buffer back to k candidates (updating the threshold) when it exceeds
  MAX_TOPK + FILTERED_CAPACITY.
- On the last scan round, do the same and additionally finalize the selection.

This deliberately selects every NaN so that it is retained and detected.
*/
template <const Config& CONFIG>
template <bool IS_WARMUP, bool IS_FINALIZE>
__simd_vf__ void Kernel<CONFIG>::select_candidates_vf(__ubuf__ Ub& ub, uint32_t keep_count,
                                                      uint32_t warmup_source_count,
                                                      uint32_t filter_source_count,
                                                      uint32_t filter_page_base,
                                                      uint32_t filter_stage) {
    constexpr uint32_t FILTER_OVERFLOW_TRIGGER = MAX_TOPK + FILTERED_CAPACITY;
    __ubuf__ float* source_value = ub.candidate_value;
    __ubuf__ uint32_t* source_index = ub.candidate_index;
    __ubuf__ uint32_t* temporary_position = ub.temporary_position;
    vector_bool mask_u32 = asc_create_mask_b32(PAT_ALL);
    vector_bool mask_u16 = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t zero_u16;
    asc_duplicate_scalar(zero_u16, uint16_t(0), mask_u16);

    uint32_t source_count = warmup_source_count;
    if constexpr (!IS_WARMUP) source_count = ub.state.result_count;

    // ---------------------------------------------------------------------
    // A. Append the candidates of the newly scanned block
    // ---------------------------------------------------------------------
    // The block-local positions are compacted into the candidate index array first (it is the
    // natural scratch: the slots they occupy are overwritten by their own materialized indices
    // in the gather loop below), then each surviving position is turned into a real row index
    // and its value is pulled out of the input staging.
    if constexpr (!IS_WARMUP) {
        const uint32_t destination_count = source_count;
        __ubuf__ float* filter_source = ub.overlay.input_staging + filter_stage * BLOCK_SIZE;
        auto* filter_source_ptr = filter_source;

        vector_uint32_t threshold_bits;
        asc_loadalign_brc(threshold_bits, ub.threshold);
        vector_store_unalign index_state;
        vector_uint32_t packed_position;
        asc_squeeze_and_storeunalign_init();
        auto* index_output = source_index + destination_count;
        vector_uint32_t position;
        asc_arange(reinterpret_cast<vector_int32_t&>(position), int32_t(0));
        uint32_t remaining_in = filter_source_count;
        #pragma unroll 1
        for (uint32_t offset = 0; offset < filter_source_count; offset += NUM_FP32_PER_VEC) {
            vector_bool active = asc_update_mask_b32(remaining_in);
            vector_float value;
            asc_loadalign_postupdate(value, filter_source_ptr, static_cast<int32_t>(NUM_FP32_PER_VEC));
            vector_bool less_equal, selected;
            asc_le(less_equal, value, reinterpret_cast<vector_float&>(threshold_bits), active); // Use le + not to select all NaN
            asc_not(selected, less_equal, active);
            asc_squeeze_and_storeunalign(index_output, packed_position, index_state, position,
                                          selected);
            asc_add_scalar(position, position, uint32_t(NUM_FP32_PER_VEC), mask_u32);
        }
        asc_squeeze_and_storeunalign_finalize(index_output, index_state);
        asc_mem_bar(VST_VLD);
        // The AR counter is only reachable from `__aicore__` code, so it is spilled to UB here
        // and read back by the scalar side after the store->load barrier.
        auto* count_scratch = reinterpret_cast<__ubuf__ uint32_t*>(ub.histogram);
        asc_storealign_squeeze_status(count_scratch);
        asc_mem_bar(VST_LD);
        source_count = destination_count + count_scratch[0] / sizeof(uint32_t);

        uint32_t remaining = source_count - destination_count;
        auto* position_in_ptr = source_index + destination_count;
        auto* value_out_ptr = source_value + destination_count;
        auto* index_out_ptr = source_index + destination_count;
        while (remaining >= NUM_FP32_PER_VEC) {
            vector_uint32_t current_position;
            asc_loadalign_postupdate(current_position, position_in_ptr,
                                     static_cast<int32_t>(NUM_FP32_PER_VEC));
            vector_float value;
            asc_gather(value, filter_source, current_position, mask_u32);
            vector_uint32_t index;
            materialize_index(ub, current_position, filter_page_base, index, mask_u32);
            asc_storealign_postupdate(value_out_ptr, value, static_cast<int32_t>(NUM_FP32_PER_VEC),
                                      mask_u32);
            asc_storealign_postupdate(index_out_ptr, index, static_cast<int32_t>(NUM_FP32_PER_VEC),
                                      mask_u32);
            remaining -= NUM_FP32_PER_VEC;
        }
        if (remaining != 0) {
            uint32_t aligned_remaining = aligned(remaining, VST_VLD_ALIGN_ELEMENTS);
            vector_bool tail = asc_update_mask_b32(remaining);
            vector_bool aligned_tail = asc_update_mask_b32(aligned_remaining);
            vector_uint32_t current_position;
            asc_loadalign(current_position, position_in_ptr);
            // Lanes past the tail must not index outside the staging block.
            vector_uint32_t position_zero;
            asc_duplicate_scalar(position_zero, uint32_t(0), mask_u32);
            asc_select(current_position, current_position, position_zero, tail);
            vector_float value;
            asc_gather(value, filter_source, current_position, tail);
            vector_uint32_t index;
            materialize_index(ub, current_position, filter_page_base, index, tail);
            // Keep the value array vector sized: the lanes past the tail get the -inf bit
            // pattern, which no later pass can select below the k-th value.
            vector_uint32_t padding;
            asc_duplicate_scalar(padding, VALUE_PADDING_BITS, mask_u32);
            vector_uint32_t value_bits;
            asc_select(value_bits, reinterpret_cast<vector_uint32_t&>(value), padding, tail);
            asc_storealign(value_out_ptr, reinterpret_cast<vector_float&>(value_bits),
                           aligned_tail);
            asc_storealign(index_out_ptr, index, tail);
            source_count = aligned(source_count, VST_VLD_ALIGN_ELEMENTS);
        }
    }

    // ---------------------------------------------------------------------
    // B. Radix rebuild: reduce the buffer back to the k largest candidates
    // ---------------------------------------------------------------------
    if (IS_WARMUP || source_count > FILTER_OVERFLOW_TRIGGER || IS_FINALIZE) {
        if constexpr (!IS_WARMUP) asc_mem_bar(VST_VLD);
        vector_uint16_t hist_low, hist_high;
        asc_loadalign(hist_low, ub.high_histogram);
        asc_loadalign(hist_high, ub.high_histogram, TOPK_HISTOGRAM_BINS / 2);
        // The (clamped) top-byte histogram only ever gains entries, so the candidates discarded
        // by an earlier rebuild still count towards the global bucket of the k-th value.
        if constexpr (!IS_WARMUP) {
            const uint32_t histogram_begin = aligned(keep_count, VST_VLD_ALIGN_ELEMENTS);
            if (source_count > histogram_begin) {
                accumulate_byte_histogram<true, 3>(hist_low, hist_high, source_value + histogram_begin,
                                                  source_count - histogram_begin, 0, 0, false);
                accumulate_nan_lane_count<false>(ub, source_value + histogram_begin,
                                                 source_count - histogram_begin);
                asc_min_scalar(hist_low, hist_low, static_cast<uint16_t>(keep_count + 1), mask_u16);
                asc_min_scalar(hist_high, hist_high, static_cast<uint16_t>(keep_count + 1), mask_u16);
                asc_storealign(ub.high_histogram, hist_low, mask_u16);
                asc_storealign(ub.high_histogram, hist_high, TOPK_HISTOGRAM_BINS / 2, mask_u16);
            }
        }

        // Radix pass 1: locate the bucket of the descending top byte that holds the k-th value.
        vector_uint16_t bucket, rank, previous_count, greater_count;
        asc_duplicate_scalar(rank, static_cast<uint16_t>(keep_count), mask_u16);
        find_bucket(bucket, hist_low, hist_high, rank);
        // The threshold slot doubles as the scratch for the scalar views computed below; it is
        // written for real once the four passes have pinned the pivot down.
        __ubuf__ uint16_t* pivot_scratch = reinterpret_cast<__ubuf__ uint16_t*>(ub.threshold);
        asc_storealign_1st(pivot_scratch, bucket);
        asc_mem_bar(VST_LD);
        const uint32_t high_bucket = pivot_scratch[0] & 0xff;
        // a_high is the ascending top-byte key; `pivot_negative` follows from it, because a
        // negative value's ascending key has its sign bit clear.
        const uint32_t a_high = 0xff - high_bucket;
        const bool pivot_negative = a_high < 0x80;
        uint32_t prefix_bits = (a_high ^ (pivot_negative ? 0xffu : 0x80u)) << 24;
        // previous_count = hist[high_bucket - 1]: the candidates strictly above the bucket.
        vector_uint16_t previous_bucket;
        asc_add_scalar(previous_bucket, bucket, uint16_t(-1), mask_u16);
        histogram_lookup(previous_count, hist_low, hist_high, previous_bucket);
        vector_bool first_bucket;
        asc_eq_scalar(first_bucket, bucket, uint16_t(0), mask_u16);
        asc_select(previous_count, zero_u16, previous_count, first_bucket);
        greater_count = previous_count;
        asc_duplicate_scalar(rank, static_cast<uint16_t>(keep_count), mask_u16);
        asc_sub(rank, rank, greater_count, mask_u16);

        // Radix passes 2..4 over the candidate buffer. The three passes differ only in the byte
        // position, so they are written out; the rank bookkeeping is shared (fold_radix_pass).
        vector_uint16_t pass_low, pass_high;
        asc_duplicate_scalar(pass_low, uint16_t(0), mask_u16);
        asc_duplicate_scalar(pass_high, uint16_t(0), mask_u16);
        accumulate_byte_histogram<false, 2>(pass_low, pass_high, source_value, source_count,
                                            prefix_bits, 0xff000000u, pivot_negative);
        fold_radix_pass(pivot_scratch, pass_low, pass_high, pivot_negative,
                        static_cast<uint16_t>(keep_count), 16, prefix_bits, rank, greater_count);
        asc_duplicate_scalar(pass_low, uint16_t(0), mask_u16);
        asc_duplicate_scalar(pass_high, uint16_t(0), mask_u16);
        accumulate_byte_histogram<false, 1>(pass_low, pass_high, source_value, source_count,
                                            prefix_bits, 0xffff0000u, pivot_negative);
        fold_radix_pass(pivot_scratch, pass_low, pass_high, pivot_negative,
                        static_cast<uint16_t>(keep_count), 8, prefix_bits, rank, greater_count);
        asc_duplicate_scalar(pass_low, uint16_t(0), mask_u16);
        asc_duplicate_scalar(pass_high, uint16_t(0), mask_u16);
        accumulate_byte_histogram<false, 0>(pass_low, pass_high, source_value, source_count,
                                            prefix_bits, 0xffffff00u, pivot_negative);
        fold_radix_pass(pivot_scratch, pass_low, pass_high, pivot_negative,
                        static_cast<uint16_t>(keep_count), 0, prefix_bits, rank, greater_count);
        // `prefix_bits` is now the exact bit pattern of the k-th largest value and `rank` holds
        // the number of candidates equal to it that still have to be taken.
        asc_storealign_1st(pivot_scratch, rank);
        asc_mem_bar(VST_LD);
        const uint32_t equal_limit = pivot_scratch[0];
        vector_uint32_t threshold_bits;
        asc_duplicate_scalar(threshold_bits, prefix_bits, mask_u32);
        asc_storealign_1st(ub.threshold, threshold_bits);

        // Strict comparison in the total order of the ascending key, so that +0 counts as above
        // -0: xor both operands with the threshold's sign-dependent mask and compare as int32.
        vector_bool threshold_negative;
        asc_lt_scalar(threshold_negative, reinterpret_cast<vector_int32_t&>(threshold_bits),
                      int32_t(0), mask_u32);
        vector_uint32_t compare_mask, negative_compare_mask;
        asc_duplicate_scalar(compare_mask, uint32_t(0), mask_u32);
        asc_duplicate_scalar(negative_compare_mask, uint32_t(0x7fffffff), mask_u32);
        asc_select(compare_mask, negative_compare_mask, compare_mask, threshold_negative);
        vector_uint32_t threshold_compare;
        asc_xor(threshold_compare, threshold_bits, compare_mask, mask_u32);

        // Collect the positions of the k candidates that survive: everything above the
        // threshold, plus the first `equal_limit` candidates equal to it.
        vector_uint32_t equal_seen, equal_limit_vec;
        asc_duplicate_scalar(equal_seen, uint32_t(0), mask_u32);
        asc_duplicate_scalar(equal_limit_vec, uint32_t(equal_limit), mask_u32);
        vector_store_unalign position_state;
        vector_uint32_t packed_position;
        asc_squeeze_and_storeunalign_init();
        uint32_t remaining = source_count;
        auto* source_value_ptr = source_value;
        vector_uint32_t position;
        asc_arange(reinterpret_cast<vector_int32_t&>(position), int32_t(0));
        #pragma unroll 1
        for (uint32_t offset = 0; offset < source_count; offset += NUM_FP32_PER_VEC) {
            vector_bool active = asc_update_mask_b32(remaining);
            vector_float value;
            asc_loadalign_postupdate(value, source_value_ptr, static_cast<int32_t>(NUM_FP32_PER_VEC));
            vector_uint32_t value_compare;
            asc_xor(value_compare, reinterpret_cast<vector_uint32_t&>(value), compare_mask, active);
            vector_bool is_greater, is_equal;
            asc_gt(is_greater, reinterpret_cast<vector_int32_t&>(value_compare),
                   reinterpret_cast<vector_int32_t&>(threshold_compare), active);
            asc_eq(is_equal, reinterpret_cast<vector_int32_t&>(value_compare),
                   reinterpret_cast<vector_int32_t&>(threshold_compare), active);
            // Running count of equal candidates up to and including this lane.
            vector_uint32_t equal_prefix, equal_inclusive;
            asc_unsqueeze(equal_prefix, is_equal);
            asc_add_scalar(equal_inclusive, equal_prefix, uint32_t(1), mask_u32);
            asc_select(equal_prefix, equal_inclusive, equal_prefix, is_equal);
            asc_add(equal_prefix, equal_prefix, equal_seen, mask_u32);
            vector_bool take_equal;
            asc_ge(take_equal, equal_limit_vec, equal_prefix, is_equal);
            vector_bool selected;
            asc_or(selected, is_greater, take_equal, active);
            asc_squeeze_and_storeunalign(temporary_position, packed_position, position_state,
                                          position, selected);
            asc_duplicate_highest(equal_seen, equal_prefix, mask_u32);
            asc_add_scalar(position, position, uint32_t(NUM_FP32_PER_VEC), mask_u32);
        }
        asc_squeeze_and_storeunalign_finalize(temporary_position, position_state);
        asc_mem_bar(VST_VLD);

        // Gather the surviving values and their indices into the front of the buffer. In-place
        // gathering is safe: window i reads positions >= i, so it never touches a slot that an
        // earlier window already wrote.
        uint32_t remaining_keep = keep_count;
        auto* position_ptr = temporary_position;
        auto* keep_value_out_ptr = source_value;
        auto* keep_index_out_ptr = source_index;
        #pragma unroll 1
        for (uint32_t offset = 0; offset < keep_count; offset += NUM_FP32_PER_VEC) {
            vector_bool active = asc_update_mask_b32(remaining_keep);
            vector_uint32_t keep_position;
            asc_loadalign_postupdate(keep_position, position_ptr,
                                     static_cast<int32_t>(NUM_FP32_PER_VEC));
            // The collect step emits exactly `keep_count` positions; clamping keeps a stale slot
            // (should the invariant ever break) from turning into an out-of-bounds UB gather.
            asc_min_scalar(keep_position, keep_position, source_count - 1, mask_u32);
            vector_float keep_value;
            asc_gather(keep_value, source_value, keep_position, active);
            vector_uint32_t keep_index;
            asc_gather(keep_index, source_index, keep_position, active);
            if (offset + NUM_FP32_PER_VEC > keep_count) {
                // Lanes past the k-th candidate get the -inf bit pattern so that no later pass
                // can select them when the buffer is scanned again.
                vector_uint32_t lane;
                asc_arange(reinterpret_cast<vector_int32_t&>(lane), static_cast<int32_t>(offset));
                vector_bool out_of_bounds;
                asc_ge_scalar(out_of_bounds, lane, static_cast<int32_t>(keep_count), mask_u32);
                vector_uint32_t padding;
                asc_duplicate_scalar(padding, VALUE_PADDING_BITS, mask_u32);
                asc_select(reinterpret_cast<vector_uint32_t&>(keep_value), padding,
                           reinterpret_cast<vector_uint32_t&>(keep_value), out_of_bounds);
            }
            asc_storealign_postupdate(keep_value_out_ptr, keep_value,
                                      static_cast<int32_t>(NUM_FP32_PER_VEC), mask_u32);
            asc_storealign_postupdate(keep_index_out_ptr, keep_index,
                                      static_cast<int32_t>(NUM_FP32_PER_VEC), mask_u32);
        }
        if constexpr (!IS_WARMUP) source_count = aligned(keep_count, VST_VLD_ALIGN_ELEMENTS);
    }
    if constexpr (!IS_WARMUP) ub.state.result_count = source_count;
}

// Prepare the output directly when the number of valid elements does not exceed top-k.
template <const Config& CONFIG>
template <bool RETURN_VALUE>
__simd_vf__ void Kernel<CONFIG>::prepare_short_row_vf(__ubuf__ Ub& ub, uint32_t valid_count,
                                                      uint32_t topk, float value_oob_fill,
                                                      int32_t idx_oob_fill) {
    vector_bool full_mask = asc_create_mask_b32(PAT_ALL);
    accumulate_nan_lane_count<true>(ub, ub.overlay.input_staging, valid_count);
    if constexpr (RETURN_VALUE) {
        __ubuf__ float* source_ptr = ub.overlay.input_staging;
        __ubuf__ float* destination_value_out_ptr = ub.candidate_value;
        vector_int32_t lane;
        vector_float fill_value;
        asc_arange(lane, int32_t(0));
        asc_duplicate_scalar(fill_value, value_oob_fill, full_mask);
        #pragma unroll 1
        for (uint32_t offset = 0; offset < topk; offset += NUM_FP32_PER_VEC) {
            vector_float value;
            asc_loadalign_postupdate(value, source_ptr, static_cast<int32_t>(NUM_FP32_PER_VEC));
            vector_bool need_fill;
            asc_ge_scalar(need_fill, lane, static_cast<int32_t>(valid_count), full_mask);
            asc_add_scalar(lane, lane, int32_t(NUM_FP32_PER_VEC), full_mask);
            asc_select(value, fill_value, value, need_fill);
            asc_storealign_postupdate(destination_value_out_ptr, value,
                                      static_cast<int32_t>(NUM_FP32_PER_VEC), full_mask);
        }
    }

    __ubuf__ uint32_t* destination_index = ub.candidate_index;
    auto* destination_index_out_ptr = destination_index;
    vector_uint32_t index_lane, fill_index;
    asc_arange(reinterpret_cast<vector_int32_t&>(index_lane), int32_t(0));
    asc_duplicate_scalar(fill_index, static_cast<uint32_t>(idx_oob_fill), full_mask);
    #pragma unroll 1
    for (uint32_t offset = 0; offset < topk; offset += NUM_FP32_PER_VEC) {
        vector_uint32_t index;
        vector_bool need_fill;
        asc_ge_scalar(need_fill, reinterpret_cast<vector_int32_t&>(index_lane),
                      static_cast<int32_t>(valid_count), full_mask);
        asc_select(index, fill_index, index_lane, need_fill);
        asc_add_scalar(index_lane, index_lane, uint32_t(NUM_FP32_PER_VEC), full_mask);
        asc_storealign_postupdate(destination_index_out_ptr, index,
                                  static_cast<int32_t>(NUM_FP32_PER_VEC), full_mask);
    }
}

template <const Config& CONFIG>
__aicore__ __attribute__((always_inline)) inline void Kernel<CONFIG>::scan_to_ub(const RowArgs& row) {
    // Unpack the per-row arguments once, so the body below reads like the algorithm.
    const uint32_t valid_len = row.valid_len;
    const uint32_t topk = row.topk;
    __gm__ float* row_in = row.row_in;
    const int32_t output_idx_offset = row.output_idx_offset;
    const bool return_value = row.return_value;
    const int32_t idx_oob_fill = row.idx_oob_fill;
    const float value_oob_fill = row.value_oob_fill;

    // The UB plan is a lens over raw UB: base address 0, so offsets are addresses.
    // Two steps instead of one so the compiler does not warn about the null dereference: the
    // "pointer" is never really dereferenced, it only carries the type.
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
            static_assert(MAX_TOPK * sizeof(float) <= sizeof(ub.overlay.input_staging),
                          "the short row must fit in the input staging");
            wait_flag(PIPE_V, PIPE_MTE2, stage_free_events[0]);
            pto_load_dynamic<float, SHUFFLE_PAGE_SIZE>(ub.overlay.input_staging, row_in, valid_len);
            event_t stage_full = event_t(Flags::INPUT_STAGE_FULL_BASE);
            set_flag(PIPE_MTE2, PIPE_V, stage_full);
            wait_flag(PIPE_MTE2, PIPE_V, stage_full);
        }
        if (return_value)
            prepare_short_row_vf<true>(ub, valid_len, topk, value_oob_fill, idx_oob_fill);
        else
            prepare_short_row_vf<false>(ub, valid_len, topk, value_oob_fill, idx_oob_fill);
        if (valid_len != 0) set_flag(PIPE_V, PIPE_MTE2, stage_free_events[0]);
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
            pto_load_dynamic<float, SHUFFLE_PAGE_SIZE>(warmup_destination, row_in + page_offset, page_count);
            set_flag(PIPE_MTE2, PIPE_V, warmup_events[logical_page_id]);
            wait_flag(PIPE_MTE2, PIPE_V, warmup_events[logical_page_id]);
            if (logical_page_id == 0)
                build_high_histogram_vf<true>(ub, warmup_destination, page_count, topk);
            else
                build_high_histogram_vf<false>(ub, warmup_destination, page_count, topk);
            ub.shuffle_page_ids[logical_page_id] = page_offset;
            num_warmup_elements += page_count;
        }

        // The page map is written by the scalar core and read by the vector core, and the two run concurrently, so the hand-off needs an explicit S->V event. Signal it as soon as the stores are issued and only wait right before the first VF that reads the map.
        event_t page_map_ready = event_t(Flags::PAGE_MAP_READY);
        set_flag(PIPE_S, PIPE_V, page_map_ready);

        const uint32_t stable_pages = num_shuffle_pages - num_warmup_pages;
        const uint32_t stable_blocks = ceil_div(stable_pages, PAGES_PER_BLOCK);
        wait_flag(PIPE_S, PIPE_V, page_map_ready);
        build_warmup_index_vf(ub, num_warmup_elements);
        // `IS_WARMUP` already forces the radix rebuild below, so there is no separate
        // "finalize" variant to pick here.
        select_candidates_vf<true>(ub, topk, num_warmup_elements, 0, 0, 0);
        ub.state.result_count = aligned(topk, VST_VLD_ALIGN_ELEMENTS);
        for (uint32_t stable_idx = 0; stable_idx < stable_blocks; ++stable_idx) {
            const uint32_t stage = stable_idx % NUM_STAGES;
            wait_flag(PIPE_V, PIPE_MTE2, stage_free_events[stage]);
            auto* block_destination = ub.overlay.input_staging + stage * BLOCK_SIZE;
            uint32_t count = 0;
            for (uint32_t page = 0; page < PAGES_PER_BLOCK; ++page) {
                const uint32_t logical_page_id =
                    num_warmup_pages + stable_idx * PAGES_PER_BLOCK + page;
                if (logical_page_id >= num_shuffle_pages) break;
                const ShufflePage physical_page = permutation.get_page_id(logical_page_id);
                const uint32_t page_offset = physical_page.start_offset;
                const uint32_t page_count = physical_page.len;
                pto_load_dynamic<float, SHUFFLE_PAGE_SIZE>(block_destination + page * SHUFFLE_PAGE_SIZE, row_in + page_offset, page_count);
                // Block-aligned page-map slot (see SHUFFLE_PAGE_CAPACITY in config.h).
                const uint32_t virtual_page_id = (stable_idx + 1) * PAGES_PER_BLOCK + page;
                ub.shuffle_page_ids[virtual_page_id] = page_offset;
                count += page_count;
            }
            set_flag(PIPE_S, PIPE_V, page_map_ready);
            event_t stage_full = event_t(Flags::INPUT_STAGE_FULL_BASE + stage);
            set_flag(PIPE_MTE2, PIPE_V, stage_full);
            wait_flag(PIPE_MTE2, PIPE_V, stage_full);
            const uint32_t page_base = (stable_idx + 1) * PAGES_PER_BLOCK;
            const bool finalize = stable_idx + 1 == stable_blocks;
            wait_flag(PIPE_S, PIPE_V, page_map_ready);
            if (finalize)
                select_candidates_vf<false, true>(ub, topk, 0, count, page_base, stage);
            else
                select_candidates_vf<false, false>(ub, topk, 0, count, page_base, stage);
            set_flag(PIPE_V, PIPE_MTE2, stage_free_events[stage]);
        }
    }

    // Native kernel dispatch resets event state. The resident executor reuses
    // the same hardware pipes for the next task, so consume each free credit.
    for (uint32_t stage = 0; stage < NUM_STAGES; ++stage) {
        wait_flag(PIPE_V, PIPE_MTE2, stage_free_events[stage]);
    }

    // Raise the NaN flag as soon as the counter is final: its only writers are the
    // `accumulate_nan_lane_count` calls above, so the wait below is satisfied early and the scalar
    // core never blocks on the index preparation, the sort or the output copies that follow.
    event_t nan_lane_count_ready = event_t(Flags::NAN_LANE_COUNT_READY);
    set_flag(PIPE_V, PIPE_S, nan_lane_count_ready);

    const uint32_t valid_count = valid_len < topk ? valid_len : topk;
    prepare_index_vf(ub, topk, valid_count, output_idx_offset);
}

template <const Config& CONFIG>
__aicore__ __attribute__((always_inline)) inline void Kernel<CONFIG>::run(const RowArgs& row) {
    scan_to_ub(row);

    const uint32_t valid_len = row.valid_len;
    const uint32_t topk = row.topk;
    __gm__ float* row_out_value = row.row_out_value;
    const bool return_value = row.return_value;
    const int32_t idx_oob_fill = row.idx_oob_fill;
    const float value_oob_fill = row.value_oob_fill;

    __ubuf__ Ub* ub_ptr = reinterpret_cast<__ubuf__ Ub*>(0);
    __ubuf__ Ub& ub = *ub_ptr;
    event_t nan_lane_count_ready = event_t(Flags::NAN_LANE_COUNT_READY);

    // A short row is already in ascending index order (the warmup sample of a short row is
    // scanned sequentially), so only the sorted_value mode has to sort it.
    const bool sort_needed =
        topk > 1 && (SORTED_VALUE || (valid_len > topk &&
                                      ceil_div(valid_len, SHUFFLE_PAGE_SIZE) > NUM_WARMUP_PAGES));
    __ubuf__ float* output_value = ub.candidate_value;
    __ubuf__ uint32_t* output_index = ub.candidate_index;
    if constexpr (SORTED_INDEX) {
        if (sort_needed) {
            LocalTensor<int32_t> source_index_tensor(TPosition::VECCALC, CANDIDATE_ARRAY_BYTES,
                                                     MAX_TOPK);
            LocalTensor<int32_t> sorted_index_tensor(TPosition::VECCALC, Ub::SORT_ARRAY0_OFFSET,
                                                     MAX_TOPK);
            LocalTensor<uint32_t> permutation_tensor(TPosition::VECCALC, Ub::SORT_ARRAY1_OFFSET,
                                                     MAX_TOPK);
            LocalTensor<uint8_t> temporary_tensor(TPosition::VECCALC, Ub::SORT_TEMPORARY_OFFSET,
                                                  SORT_TEMPORARY_BYTES);
            AscendC::Sort<int32_t, true, DEFAULT_SORT_CONFIG>(
                sorted_index_tensor, permutation_tensor, source_index_tensor, temporary_tensor,
                topk);
            if (return_value) {
                get_sorted_value_vf(ub, topk);
                output_value = reinterpret_cast<__ubuf__ float*>(Ub::SORT_ARRAY1_OFFSET);
            }
            output_index = reinterpret_cast<__ubuf__ uint32_t*>(Ub::SORT_ARRAY0_OFFSET);
        }
    } else if constexpr (SORTED_VALUE) {
        if (sort_needed) {
            // The merge path takes a 32-aligned count. A short row sorts only its valid elements,
            // because the fill values that follow let nothing be compared against them (a fill can
            // be smaller than a valid value); a full row sorts topk, padded with -inf. Either way
            // only the smallest aligned window above the sorted count is touched.
            const bool short_row = valid_len <= topk;
            const uint32_t sort_input = short_row ? valid_len : topk;
            const uint32_t sort_count = aligned(sort_input, SORT_ELEMENT_ALIGN);
            pad_sort_tail_vf(ub, sort_input, sort_count);
            // The 6-argument overload takes the row indices as the sort payload, so it returns the
            // sorted values and the sorted indices together and the permutation gather that the
            // radix path needs disappears.
            LocalTensor<float> source_value_tensor(TPosition::VECCALC, 0, SORT_COUNT);
            LocalTensor<uint32_t> source_index_tensor(TPosition::VECCALC, CANDIDATE_ARRAY_BYTES,
                                                      SORT_COUNT);
            LocalTensor<float> merged_tensor(TPosition::VECCALC, Ub::SORT_ARRAY0_OFFSET,
                                             2 * SORT_COUNT);
            LocalTensor<uint32_t> index_tensor(TPosition::VECCALC, Ub::SORT_ARRAY1_OFFSET,
                                               SORT_COUNT);
            LocalTensor<uint8_t> temporary_tensor(TPosition::VECCALC, Ub::SORT_TEMPORARY_OFFSET,
                                                  SORT_TEMPORARY_BYTES);
            // A row with no valid element has nothing to sort, and the library requires a
            // positive count; the fill restoration below still covers the whole output.
            if (sort_count != 0) {
                AscendC::Sort<float, uint32_t, true, SORT_MERGE_DESCENDING>(
                    merged_tensor, index_tensor, source_value_tensor, source_index_tensor,
                    temporary_tensor, sort_count);
            }
            output_value = reinterpret_cast<__ubuf__ float*>(Ub::SORT_ARRAY0_OFFSET);
            output_index = reinterpret_cast<__ubuf__ uint32_t*>(Ub::SORT_ARRAY1_OFFSET);
            if (short_row) restore_short_row_fill_vf(ub, sort_input, topk, value_oob_fill, idx_oob_fill);
        }
    }

    if (return_value) {
        event_t value_ready = event_t(Flags::OUTPUT_READY);
        set_flag(PIPE_V, PIPE_MTE3, value_ready);
        wait_flag(PIPE_V, PIPE_MTE3, value_ready);
        pto_store_dynamic<float, MAX_TOPK>(row_out_value, output_value, topk);
    }
    store_index(ub, reinterpret_cast<__ubuf__ int32_t*>(output_index), row.row_out_index, topk);

    // Already satisfied: the flag was raised before the output work, and nothing after that point
    // touches the counter.
    wait_flag(PIPE_V, PIPE_S, nan_lane_count_ready);
    const bool has_nan = ub.state.nan_lane_count != 0;
    if (has_nan) {
        if (row.abort_when_nan_found) {
            trap();
        } else {
            // Exception path: the index output in GM was already written with the regular
            // indices, so overwrite it with the NaN sentinel and copy it again. The first copy may
            // still be reading `output_index`, so drain every pipe before rewriting it; the
            // barrier sits inside this branch, so the common path never pays for it.
            PipeBarrier<PIPE_ALL>();
            fill_nan_sentinel_vf(ub, reinterpret_cast<__ubuf__ int32_t*>(output_index), topk);
            store_index(ub, reinterpret_cast<__ubuf__ int32_t*>(output_index), row.row_out_index,
                        topk);
        }
    }
}

/*
Widen `count` int32 indices into int64, sign extended. One source vector (64 int32) turns into two
destination vectors: `asc_intlv` interleaves the low and the high word of each value, and its two
outputs are the first and the second half of the widened window. The tail window is masked per
half, because an output lane is a 32-bit word while the valid region is measured in values.
*/
template <const Config& CONFIG>
__simd_vf__ void Kernel<CONFIG>::widen_index_vf(__ubuf__ Ub& ub, __ubuf__ int32_t* source,
                                                __ubuf__ int64_t* destination, uint32_t count) {
    vector_bool mask_u32 = asc_create_mask_b32(PAT_ALL);
    vector_int32_t minus_one, zero;
    asc_duplicate_scalar(minus_one, int32_t(-1), mask_u32);
    asc_duplicate_scalar(zero, int32_t(0), mask_u32);
    auto* source_ptr = source;
    auto* destination_ptr = reinterpret_cast<__ubuf__ int32_t*>(destination);
    constexpr uint32_t HALF = NUM_FP32_PER_VEC / 2;
    #pragma unroll 1
    for (uint32_t offset = 0; offset < count; offset += NUM_FP32_PER_VEC) {
        vector_int32_t value;
        asc_loadalign_postupdate(value, source_ptr, static_cast<int32_t>(NUM_FP32_PER_VEC));
        vector_bool negative;
        asc_lt_scalar(negative, value, int32_t(0), mask_u32);
        vector_int32_t high;
        asc_select(high, minus_one, zero, negative);
        vector_int32_t low_half, high_half;
        asc_intlv(low_half, high_half, value, high);
        // The last window may hold fewer than a full vector. Each value occupies two output lanes,
        // so the two halves are masked separately; the counts are locals because
        // `asc_update_mask_b32` post-decrements its argument.
        const uint32_t window = count - offset < NUM_FP32_PER_VEC ? count - offset
                                                                 : NUM_FP32_PER_VEC;
        uint32_t low_valid = window < HALF ? 2 * window : NUM_FP32_PER_VEC;
        uint32_t high_valid = window <= HALF ? 0 : 2 * (window - HALF);
        vector_bool low_mask = asc_update_mask_b32(low_valid);
        vector_bool high_mask = asc_update_mask_b32(high_valid);
        asc_storealign(destination_ptr, low_half, low_mask);
        asc_storealign(destination_ptr + NUM_FP32_PER_VEC, high_half, high_mask);
        destination_ptr += 2 * NUM_FP32_PER_VEC;
    }
}

template <const Config& CONFIG>
__aicore__ void Kernel<CONFIG>::store_index(__ubuf__ Ub& ub, __ubuf__ int32_t* source,
                                            __gm__ void* destination, uint32_t count) {
    auto* out = reinterpret_cast<__gm__ OutIdxT*>(destination);
    __ubuf__ int32_t* copy_source = source;
    uint32_t copy_bytes = count * sizeof(int32_t);
    if constexpr (OUT_IDX_INT64) {
        // The widened copy is twice as wide, so it needs a staging area; the Sort temporary buffer
        // is free here and sized for it (see OUT_IDX_WIDEN_BYTES in config.h).
        auto* widened = reinterpret_cast<__ubuf__ int64_t*>(ub.overlay.sort.temporary);
        widen_index_vf(ub, source, widened, count);
        copy_source = reinterpret_cast<__ubuf__ int32_t*>(widened);
        copy_bytes = count * sizeof(int64_t);
    }
    event_t output_ready = event_t(Flags::OUTPUT_READY);
    set_flag(PIPE_V, PIPE_MTE3, output_ready);
    wait_flag(PIPE_V, PIPE_MTE3, output_ready);
    pto_store_dynamic<OutIdxT, MAX_TOPK>(out, reinterpret_cast<__ubuf__ OutIdxT*>(copy_source), count);
}

}  // namespace topk_select_ascend_fp32

namespace topk_select_ascend_fp32 {

inline constexpr Config SAMPLING_CONFIG{1024, false, false, false};

template <const Config& CONFIG>
__aicore__ __attribute__((always_inline)) inline void Kernel<CONFIG>::run_to_ub(const RowArgs& row) {
    scan_to_ub(row);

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
inline constexpr uint32_t QUERY_WIDTH = 3;
inline constexpr uint64_t SEED_OFFSET = 1000000007ULL;
inline constexpr int64_t POSITION_STEP = 10000019LL;

template <typename T>
__aicore__ inline __gm__ T* sampling_data(__gm__ int64_t* args, uint32_t index) {
    auto* tensor = reinterpret_cast<__gm__ Tensor*>(args[index]);
    return reinterpret_cast<__gm__ T*>(tensor->buffer.addr) + tensor->start_offset;
}

__aicore__ inline uint32_t sampling_rows(__gm__ int64_t* args, uint32_t index) {
    return reinterpret_cast<__gm__ Tensor*>(args[index])->shapes[0];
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
    uint32_t pool_slots,
    uint32_t row,
    uint32_t step) {
    __ubuf__ Ub* ub_ptr = reinterpret_cast<__ubuf__ Ub*>(0);
    __ubuf__ Ub& ub = *ub_ptr;

    const int32_t slot = read_gm_coherent(slots + row);
    const bool write_pool = slot > 0 && static_cast<uint32_t>(slot) < pool_slots;
    const float temperature = read_gm_coherent(temperatures + row);
    const float target = read_gm_coherent(top_ps + row);
    const float inv_temp = 1.0f / temperature;

    // Overlap MTE3 index_pool store with single-VF softmax + top-p + CDF computation.
    if (write_pool) {
        event_t idx_ready = event_t(0);
        set_flag(PIPE_V, PIPE_MTE3, idx_ready);
        wait_flag(PIPE_V, PIPE_MTE3, idx_ready);
        topk_select_ascend_fp32::pto_store_dynamic_notalloc<int32_t, TOPK>(
            index_pool + (static_cast<uint32_t>(slot) * QUERY_WIDTH + step) * TOPK,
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
            prob_pool + (static_cast<uint32_t>(slot) * QUERY_WIDTH + step) * TOPK,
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
        write_gm_bypass(tokens + row * QUERY_WIDTH + step, sampled_token);
        if (write_pool) {
            write_gm_bypass(token_pool + static_cast<uint32_t>(slot) * QUERY_WIDTH + step, sampled_token);
        }
    } else {
        sampled_token = read_gm_coherent(tokens + row * QUERY_WIDTH + step);
        if (write_pool) {
            write_gm_bypass(token_pool + static_cast<uint32_t>(slot) * QUERY_WIDTH + step, sampled_token);
        }
    }

    // Fused next-step W1 embedding gather (512B, L2-warm NormalFirstVictim for immediate W2 read).
    if (step + 1u < QUERY_WIDTH) {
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

static __aicore__ __attribute__((noinline)) void run_direct(
    __gm__ int64_t* args, uint32_t row, uint32_t pool_slots) {
    using namespace topk_select_ascend_fp32;

    const uint32_t step = static_cast<uint32_t>(args[16]);

    RowArgs r;
    r.row_in = sampling_data<float>(args, 0) + (row * QUERY_WIDTH + step) * VOCAB;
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
        pool_slots,
        row,
        step);
}

static __aicore__ __attribute__((noinline)) void run_shard(__gm__ int64_t* args, uint32_t worker) {
    using namespace topk_select_ascend_fp32;

    const uint32_t step = static_cast<uint32_t>(args[16]);
    const uint32_t shards = static_cast<uint32_t>(args[17]);
    const uint32_t row = worker / shards;
    const uint32_t shard = worker % shards;
    const uint32_t shard_len = VOCAB / shards;
    const uint32_t shard_offset = shard * shard_len;

    RowArgs r;
    r.row_in = sampling_data<float>(args, 0) + (row * QUERY_WIDTH + step) * VOCAB + shard_offset;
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

static __aicore__ __attribute__((noinline)) void run_merge(
    __gm__ int64_t* args, uint32_t row, uint32_t pool_slots) {
    using namespace topk_select_ascend_fp32;

    const uint32_t step = static_cast<uint32_t>(args[16]);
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
        pool_slots,
        row,
        step);
}

}  // namespace markov_fused

static __aicore__ void markov_topk_dispatch(__gm__ int64_t* args) {
    set_ctrl(sbitset0(get_ctrl(), 60));
    asc_init();
    const int64_t pc = asc_get_program_counter() & 0xFFFFFFFFFFFF;
    asc_icache_preload(reinterpret_cast<void*>(pc), 8);
    using namespace markov_fused;
    const uint32_t mode = static_cast<uint32_t>(args[18]);
    const uint32_t shards = static_cast<uint32_t>(args[17]);
    const uint32_t batch = sampling_rows(args, 6);
    const uint32_t pool_rows = sampling_rows(args, 10);
    const uint32_t pool_slots = pool_rows / QUERY_WIDTH;
    if (static_cast<uint64_t>(args[16]) >= QUERY_WIDTH || mode > 2 || shards == 0 || shards > 8 ||
        batch >= pool_slots || sampling_rows(args, 0) != batch * QUERY_WIDTH ||
        pool_rows % QUERY_WIDTH != 0 || sampling_rows(args, 11) != pool_rows || sampling_rows(args, 12) != pool_rows) {
        trap();
    }
    const uint32_t work = mode == 1u ? batch * shards : batch;
    const uint32_t workers = get_block_num(args);
    for (uint32_t item = get_block_idx(args); item < work; item += workers) {
        if (mode == 0u) {
            run_direct(args, item, pool_slots);
        } else if (mode == 1u) {
            run_shard(args, item);
        } else {
            run_merge(args, item, pool_slots);
        }
        // Retire the previous row's stores before reusing the UB for the next scan.
        asc_sync_pipe(PIPE_ALL);
    }
}
