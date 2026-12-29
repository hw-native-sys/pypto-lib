#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include <acl/acl.h>
#include <dsv41_k7/draft_if.hpp>

#include "target_stage_bindings.hpp"
#include "weights_mmap.hpp"

namespace dsv41_k7::runtime {

struct DraftDeviceBuffer {
    uint64_t address;
    size_t bytes;
};
static_assert(sizeof(DraftDeviceBuffer) == 2 * sizeof(uint64_t));

struct DraftHeadBinding {
    uint64_t packet;
    uint64_t normalized;
    uint64_t logits;
    uint64_t fault;
};
static_assert(sizeof(DraftHeadBinding) == 4 * sizeof(uint64_t));

struct DraftLayerInputs {
    draft::DraftAttentionBinding attention;
    TargetMesh attention_collective;
    draft::DraftMoeBinding moe;
    TargetMesh moe_collective;
    std::array<uint64_t, 48> grouped_tp8;
    uint64_t attention_stream{};
    uint64_t moe_stream{};
    uint64_t next_attention{};
};

struct DraftMarkovInputs {
    std::array<uint32_t, 12> mesh;
    uint64_t anchor;
    uint64_t hidden;
    uint64_t logits;
    uint64_t enabled;
};

struct DraftMarkovBinding {
    uint64_t packet;
    uint64_t ids;
    uint64_t confidence;
};
static_assert(sizeof(DraftMarkovBinding) == 3 * sizeof(uint64_t));

struct DraftTailInputs {
    uint64_t target_residual;
    uint64_t target_mix;
    uint64_t draft_residual;
    uint64_t draft_mix;
    draft::DraftContextBinding context;
    draft::DraftSelectBinding selection;
    std::array<DraftLayerInputs, kDraftLayers> layers;
    std::array<uint32_t, 12> markov_mesh;
    uint64_t anchor;
    // Native accept tensor descriptors and scalars. The binder fills slots
    // 8 and 9 so accept, Markov and commit share anchor/enable storage.
    std::array<uint64_t, 22> accept;
    uint64_t promote;
    std::array<uint64_t, 10> commit;
    int32_t initial_mode;
};

struct DraftLaunchBinding {
    uint64_t tail;
    uint64_t target_head;
    DraftHeadBinding draft_head;
    uint64_t enabled;
    uint64_t fault;
};
static_assert(sizeof(DraftLaunchBinding) == 8 * sizeof(uint64_t));

// One rank, on the already selected ACL context. The session supplies live
// history, epochs and peer windows through DraftTailInputs. Synchronize that
// session's streams before destroying the binder.
class DraftBinder {
public:
    DraftBinder(const Weights& weights, uint32_t rank, bool draft_strips = false);
    ~DraftBinder();
    DraftBinder(const DraftBinder&) = delete;
    DraftBinder& operator=(const DraftBinder&) = delete;

    DraftDeviceBuffer weight(const std::string& name, int layer = -1) const;
    void stage_mla_v9(const Weights& weights);
    DraftDeviceBuffer mla_v9_weight(const std::string& name, int layer) const;
    DraftDeviceBuffer mla_v9_rank_weight(const std::string& name) const;
    uint64_t reserve(size_t bytes);
    uint64_t upload(const void* source, size_t bytes);
    DraftHeadBinding bind_head(uint32_t rows, uint64_t residual = 0, uint64_t mix = 0,
                               uint32_t trace_per_core = 0, uint64_t shared_fault = 0);
    DraftMarkovBinding bind_markov(const DraftMarkovInputs& input);
    uint64_t allocate_markov_table();
    uint64_t markov_w2_shard() const;
    DraftLaunchBinding bind_tail(const DraftTailInputs& input, uint32_t trace_per_core = 0);

    size_t bank_count() const { return banks_.size(); }
    uint64_t weight_bytes() const { return weight_bytes_; }

private:
    uint8_t* allocate(size_t bytes, bool zero);
    void load_weights(const Weights& weights);
    void release() noexcept;

    uint32_t rank_;
    bool draft_strips_;
    aclrtContext context_{};
    std::vector<void*> allocations_;
    std::map<std::string, DraftDeviceBuffer> banks_;
    std::map<std::string, DraftDeviceBuffer> mla_v9_banks_;
    uint64_t weight_bytes_{};
    uint64_t markov_table_{};
};
}  // namespace dsv41_k7::runtime
