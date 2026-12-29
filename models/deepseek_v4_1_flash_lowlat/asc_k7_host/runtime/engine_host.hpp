#pragma once

#include <acl/acl.h>
#include <array>
#include <filesystem>
#include <functional>
#include <memory>
#include <vector>

#include "ipc_mesh.hpp"
#include "target_binder.hpp"

namespace dsv41_k7::runtime {
class GraphTimerA5 {
public:
    GraphTimerA5();
    ~GraphTimerA5();
    GraphTimerA5(const GraphTimerA5&) = delete;
    GraphTimerA5& operator=(const GraphTimerA5&) = delete;

    aclError begin(aclrtStream stream) const;
    aclError end(aclrtStream stream) const;
    aclError elapsed_ms(float* ms) const;

private:
    aclrtEvent begin_{}, end_{};
};

// ACL is initialized by the owning benchmark process. All device addresses
// passed to EngineMesh have to share the corresponding rank's context.
class EngineMesh {
public:
    EngineMesh(const IpcMesh::Devices &devices, size_t window_bytes);
    ~EngineMesh();
    EngineMesh(const EngineMesh &) = delete;
    EngineMesh &operator=(const EngineMesh &) = delete;

    void select(uint32_t rank) const;
    const IpcMesh &windows() const { return *windows_; }
    aclrtStream stream(uint32_t rank) const { return streams_.at(rank); }
    void synchronize(int32_t timeout_ms) const;
    void abort_streams() const noexcept;

private:
    void release() noexcept;
    aclrtContext previous_{};
    IpcMesh::Contexts contexts_{};
    IpcMesh::Streams streams_{};
    std::unique_ptr<IpcMesh> windows_;
};

class EngineLibrary {
public:
    EngineLibrary(const std::filesystem::path &path, bool profile);
    ~EngineLibrary();
    EngineLibrary(const EngineLibrary &) = delete;
    EngineLibrary &operator=(const EngineLibrary &) = delete;

    bool profile() const { return profile_; }
    void enqueue(const TargetRunBuffers &buffers, aclrtStream stream) const;
    void build_markov_table(uint64_t previous, uint64_t weights, uint64_t output, aclrtStream stream) const;

private:
    using Launch = int (*)(const EnginePacket *, const EngineRun *, const TargetInputs *, void *);
    void *handle_{};
    Launch launch_{};
    using BuildMarkov = int (*)(void *, void *, void *, void *);
    BuildMarkov build_markov_{};
    bool profile_;
};

struct EngineRankBatch {
    TargetLaunch launch;
    TargetRunBuffers storage;
    TargetStateCoverage coverage;
    uint64_t target_logits;
    uint64_t draft_logits;
    uint64_t diagnostic_output{};
};

struct EngineRankResult {
    EngineBatchReceipt batch;
    std::vector<StepReceipt> steps;
    std::array<EngineLaneStatus, kTotalCores> lanes;
    std::vector<ProfEvent> trace;
    float span_ms;
    double launch_offset_us;
};

using EngineBatches = std::array<EngineRankBatch, kTpWorldSize>;
using EnginePhase = std::array<EngineRankResult, kTpWorldSize>;
using RejectedTrace = std::function<void(const EnginePhase &, const std::string &)>;

// Replay checks the collective trajectory before accepting either measured phase.
EnginePhase run_engine_batch(const EngineMesh &mesh, const EngineLibrary &library,
                            const EngineBatches &ranks, int32_t timeout_ms, const RejectedTrace &rejected_trace = {});

// The phase factory restores the original committed state and builds a fresh
// binding each time. Warmup and timing share the resulting recurrence.
void run_agentx_paired(const EngineMesh &mesh, const IpcMesh::Devices &devices,
                       const EngineLibrary &mode_a, const EngineLibrary &mode_b,
                       const std::filesystem::path &cache_manifest, const std::filesystem::path &reference,
                       const std::filesystem::path &output, const std::function<EngineBatches(bool)> &restore,
                       uint32_t warmup_steps);
void run_agentx_diagnostic(const EngineMesh &mesh, const IpcMesh::Devices &devices,
                            const EngineLibrary &mode_a, const EngineLibrary &mode_b,
                            const std::filesystem::path &cache_manifest, const std::filesystem::path &reference,
                            const std::filesystem::path &output, const std::function<EngineBatches(bool)> &restore,
                            bool tail_pipeline = false);
}  // namespace dsv41_k7::runtime

extern "C" uint32_t dsv41_k7_engine_abi();
