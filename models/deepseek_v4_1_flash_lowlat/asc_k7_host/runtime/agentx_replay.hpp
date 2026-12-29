#pragma once

#include <array>
#include <filesystem>
#include <vector>

#include "engine_host.hpp"

namespace dsv41_k7::runtime {

// Greedy token parity uses the frozen AgentX output stream across all accepted
// spans. It is independent of the reference's earlier speculative step width.
class AgentXReplay {
public:
    AgentXReplay(const std::filesystem::path& cache_manifest, const std::filesystem::path& reference);
    void verify(const std::array<EngineRankResult, kTpWorldSize>& ranks);

    size_t accepted_tokens() const { return accepted_tokens_; }
    size_t steps() const { return steps_; }
    int32_t position() const { return position_; }

private:
    std::vector<int32_t> expected_;
    std::array<int32_t, kStepRows> verification_{};
    size_t accepted_tokens_{};
    size_t steps_{};
    int32_t position_{};
};

void compare_agentx_modes(const std::array<EngineRankResult, kTpWorldSize>& mode_a,
                          const std::array<EngineRankResult, kTpWorldSize>& mode_b);
}  // namespace dsv41_k7::runtime
