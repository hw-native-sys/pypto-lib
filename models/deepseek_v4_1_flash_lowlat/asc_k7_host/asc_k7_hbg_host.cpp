#include "asc_k7_hbg_host.h"

#include "runtime/agentx_replay.hpp"
#include "runtime/draft_rank_packets.hpp"
#include "runtime/target_model_packets.hpp"
#include "runtime/target_prepare_host.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <future>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace dsv41_k7;
using namespace dsv41_k7::runtime;
namespace fs = std::filesystem;

static_assert(kTpWorldSize == 8 && kSpecDraftTokens == 7 && kStepRows == 8);
static_assert(sizeof(AscK7RankHandles) == 48 && sizeof(AscK7HostReceipt) == 60);

using HostClock = std::chrono::steady_clock;
const auto host_log_start = HostClock::now();

__attribute__((format(printf, 1, 2)))
void host_log(const char *format, ...) noexcept
{
    char message[512];
    va_list args;
    va_start(args, format);
    std::vsnprintf(message, sizeof(message), format, args);
    va_end(args);
    const auto elapsed = std::chrono::duration<double>(HostClock::now() - host_log_start).count();
    std::fprintf(stderr, "[ASC_K7_HOST +%.2fs] %s\n", elapsed, message);
    std::fflush(stderr);
}

// Only trace the underlying embedding/Engram IPC installation. Link-time
// wrappers keep the pinned native object files and ACL calls intact.
thread_local int ipc_rank = -1;
thread_local bool ipc_engram_returned = false;

class IpcStageLog {
public:
    explicit IpcStageLog(size_t rank) noexcept { ipc_rank = static_cast<int>(rank); }
    ~IpcStageLog() { ipc_engram_returned = false; ipc_rank = -1; }
    IpcStageLog(const IpcStageLog&) = delete;
    IpcStageLog& operator=(const IpcStageLog&) = delete;
};

void check(aclError status, const char *operation)
{
    if (status != ACL_SUCCESS)
        throw std::runtime_error(std::string(operation) + " ACL " + std::to_string(status));
}

void initialize_acl()
{
    const auto status = aclInit(nullptr);
    if (status != ACL_ERROR_REPEAT_INITIALIZE) check(status, "Initialize ACL");
}

class ContextGuard {
public:
    ContextGuard() noexcept { aclrtGetCurrentContext(&previous_); }
    ~ContextGuard() { if (previous_) aclrtSetCurrentContext(previous_); }
    ContextGuard(const ContextGuard &) = delete;
    ContextGuard &operator=(const ContextGuard &) = delete;

private:
    aclrtContext previous_{};
};

aclrtContext primary_context(int32_t device)
{
    check(aclrtSetDevice(device), "Select primary ACL device");
    aclrtContext context{};
    check(aclrtGetCurrentContext(&context), "Read primary ACL context");
    if (!context) throw std::runtime_error("ACL did not return a primary context");
    return context;
}

template <class Fn>
void parallel_ranks(const char *stage, Fn &&fn)
{
    std::array<std::future<void>, kTpWorldSize> workers;
    for (size_t rank = 0; rank < workers.size(); ++rank) {
        workers[rank] = std::async(std::launch::async, [&, rank] {
            try { fn(rank); }
            catch (const std::exception &error) {
                host_log("%s rank=%zu failed: %s", stage, rank, error.what());
                throw;
            } catch (...) {
                host_log("%s rank=%zu failed: unknown native error", stage, rank);
                throw;
            }
        });
    }

    std::exception_ptr error;
    for (auto &worker : workers) {
        try { worker.get(); }
        catch (...) { if (!error) error = std::current_exception(); }
    }
    if (error) std::rethrow_exception(error);
}

class PrimaryContextMesh {
public:
    explicit PrimaryContextMesh(const IpcMesh::Devices &devices)
    {
        host_log("PrimaryContextMesh start");
        initialize_acl();
        const ContextGuard caller;
        try {
            for (size_t rank = 0; rank < devices.size(); ++rank) {
                host_log("primary_context rank=%zu device=%d start", rank, devices[rank]);
                contexts_[rank] = primary_context(devices[rank]);
                host_log("primary_context rank=%zu device=%d done", rank, devices[rank]);
                host_log("create staging stream rank=%zu start", rank);
                check(aclrtCreateStream(&streams_[rank]), "Create rank staging stream");
                host_log("create staging stream rank=%zu done", rank);
            }
            const auto window_bytes = target_rank_ipc_bytes();
            host_log("IpcMesh start window_bytes_per_rank=%zu", window_bytes);
            windows_ = std::make_unique<IpcMesh>(devices, contexts_, window_bytes);
            host_log("IpcMesh done window_bytes_per_rank=%zu", windows_->bytes());
        } catch (...) {
            release();
            throw;
        }
    }

    ~PrimaryContextMesh() { release(); }
    PrimaryContextMesh(const PrimaryContextMesh &) = delete;
    PrimaryContextMesh &operator=(const PrimaryContextMesh &) = delete;

    void select(size_t rank) const
    {
        check(aclrtSetCurrentContext(contexts_.at(rank)), "Set rank primary ACL context");
    }
    aclrtStream stream(size_t rank) const { return streams_.at(rank); }
    const IpcMesh &windows() const { return *windows_; }

    void synchronize(int32_t timeout_ms) const
    {
        const ContextGuard caller;
        select(0);  // IpcMesh preserves an already selected context.
        windows_->rank_barrier(streams_, timeout_ms);
    }

private:
    void release() noexcept
    {
        const ContextGuard caller;
        for (size_t rank = 0; rank < streams_.size(); ++rank) {
            if (!streams_[rank] || aclrtSetCurrentContext(contexts_[rank]) != ACL_SUCCESS) continue;
            aclrtSynchronizeStreamWithTimeout(streams_[rank], 1000);
            aclrtDestroyStream(streams_[rank]);
            streams_[rank] = nullptr;
        }
        windows_.reset();
    }

    IpcMesh::Contexts contexts_{};
    IpcMesh::Streams streams_{};
    std::unique_ptr<IpcMesh> windows_;
};

void write_device(uint64_t address, const void *data, size_t bytes, const char *operation)
{
    check(aclrtMemcpy(reinterpret_cast<void *>(address), bytes, data, bytes, ACL_MEMCPY_HOST_TO_DEVICE), operation);
}

void read_device(void *data, uint64_t address, size_t bytes, const char *operation)
{
    check(aclrtMemcpy(data, bytes, reinterpret_cast<const void *>(address), bytes, ACL_MEMCPY_DEVICE_TO_HOST), operation);
}

void clear_device(uint64_t address, size_t bytes)
{
    check(aclrtMemset(reinterpret_cast<void *>(address), bytes, 0, bytes), "Clear engine receipt");
}

struct BoundRank {
    TargetRunBuffers buffers{};
    std::array<uint64_t, 3> prepare{};
    uint64_t target_logits{};
    uint64_t draft_logits{};
};

class Host {
public:
    Host(const IpcMesh::Devices &devices, fs::path inputs, fs::path lut, bool tail_pipeline)
        : inputs_(std::move(inputs)), lut_(std::move(lut)), tail_pipeline_(tail_pipeline)
    {
        host_log("Host::Host start tail_pipeline=%d", static_cast<int>(tail_pipeline_));
        const auto manifest = inputs_ / "cache" / "manifest.json";
        const AgentXReplay lineage(manifest, inputs_ / "reference.json");
        host_log("AgentX fixture done");
        const Weights weights;
        require_rank_filepin(weights);
        require_target_mla_l0b(weights);
        host_log("Weights done tensors=%zu routed_layout=%s", weights.tensor_count(),
                 weights.routed_nz() ? "nz (tmpfs)" : "legacy");
        for (size_t rank = 0; rank < images_.size(); ++rank)
            images_[rank] = plan_target_cache(manifest, rank);
        host_log("plan_target_cache done ranks=%zu", images_.size());

        mesh_ = std::make_unique<PrimaryContextMesh>(devices);
        host_log("parallel rank staging start");
        parallel_ranks("rank staging", [&](size_t rank) {
            host_log("StagedTargetRank rank=%zu start", rank);
            mesh_->select(rank);
            auto state = std::make_unique<StagedTargetRank>(weights, images_[rank], rank, tail_pipeline_);
            host_log("StagedTargetRank rank=%zu done", rank);
            host_log("stage_ipc rank=%zu start", rank);
            {
                const IpcStageLog trace(rank);
                state->stage_ipc(weights, mesh_->windows().bases(rank), mesh_->windows().bytes());
            }
            host_log("stage_ipc rank=%zu done", rank);
            ranks_[rank] = std::move(state);
        });
        host_log("parallel rank staging joined");
        host_log("mesh_->synchronize(3000) start");
        mesh_->synchronize(3000);
        host_log("mesh_->synchronize(3000) done");

        if (tail_pipeline_) {
            host_log("stage_mla_v9 start");
            parallel_ranks("stage_mla_v9", [&](size_t rank) {
                host_log("stage_mla_v9 rank=%zu start", rank);
                mesh_->select(rank);
                ranks_[rank]->draft().stage_mla_v9(weights);
                host_log("stage_mla_v9 rank=%zu done", rank);
            });
            host_log("stage_mla_v9 joined");
        }

        const ContextGuard caller;
        constexpr double GiB = 1024.0 * 1024.0 * 1024.0;
        for (size_t rank = 0; rank < ranks_.size(); ++rank) {
            host_log("aclrtGetMemInfo rank=%zu start", rank);
            mesh_->select(rank);
            size_t free = 0, total = 0;
            check(aclrtGetMemInfo(ACL_HBM_MEM, &free, &total), "Query Markov HBM capacity");
            host_log("aclrtGetMemInfo rank=%zu done free=%.2f GiB total=%.2f GiB markov=%.2f GiB",
                     rank, free / GiB, total / GiB, draft::kMarkovTableBytes / GiB);
            if (free < draft::kMarkovTableBytes)
                throw std::runtime_error("Insufficient Markov HBM on rank " + std::to_string(rank));
        }
        for (size_t rank = 0; rank < ranks_.size(); ++rank) {
            host_log("allocate_markov_table rank=%zu start", rank);
            mesh_->select(rank);
            auto &draft = ranks_[rank]->draft();
            auto &handles = handles_[rank];
            handles.markov_w1 = draft.weight("markov_markov_w1").address;
            handles.markov_w2 = draft.markov_w2_shard();
            handles.markov_table = draft.allocate_markov_table();
            host_log("allocate_markov_table rank=%zu done", rank);
        }
        host_log("Host::Host return");
    }

    void markov_handles(AscK7RankHandles *out) const
    {
        for (size_t rank = 0; rank < handles_.size(); ++rank) {
            const auto &h = handles_[rank];
            out[rank] = {0, 0, 0, h.markov_w1, h.markov_w2, h.markov_table};
        }
    }

    void restore(uint32_t max_steps, int32_t position_limit, AscK7RankHandles *out)
    {
        host_log("Host::restore start max_steps=%u position_limit=%d", max_steps, position_limit);
        if (!max_steps || max_steps > kMaxPersistentSteps)
            throw std::invalid_argument("Invalid AgentX receipt count");
        for (const auto &image : images_) {
            if (position_limit < static_cast<int64_t>(image.coverage.position) + kStepRows)
                throw std::invalid_argument("AgentX position limit cannot fit a verification batch");
        }

        steps_ = 0;
        std::array<BoundRank, kTpWorldSize> restored{};
        try {
            parallel_ranks("Host::restore", [&](size_t rank) {
                host_log("Host::restore rank=%zu start", rank);
                mesh_->select(rank);
                auto &state = *ranks_[rank];
                const auto &image = images_[rank];
                state.reset_ipc();
                host_log("Host::restore rank=%zu reset_ipc done", rank);
                state.restore_cache(image);
                host_log("Host::restore rank=%zu restore_cache done", rank);
                auto prepared = bind_target_prepare(state, inputs_ / "prepare", image.coverage);
                prepared.inputs.hc_notice = state.prepare_hc_notice(mesh_->stream(rank));
                host_log("Host::restore rank=%zu prepare and HC notice done", rank);
                const auto peers = mesh_->windows().bases(rank);
                const auto carry = reserve_rank_draft_carry(state);
                const auto model = bind_target_model(state, prepared, peers, rank, image.history_capacity,
                                                     {carry.source_journal, carry.taps}, lut_, nullptr, nullptr);
                const auto draft = bind_rank_draft(state, prepared, model.final_residual, model.final_mix,
                                                   peers, rank, 0, carry, image.history_capacity,
                                                   model.activation_lut, tail_pipeline_, false);
                host_log("Host::restore rank=%zu Target and Draft binding done", rank);

                auto &binding = restored[rank];
                binding.prepare = {prepared.data[0], prepared.data[1], prepared.data[2]};
                auto &buffers = binding.buffers;
                buffers.layers = state.reserve(sizeof(LayerDesc) * kTargetLayers);
                buffers.packet = state.reserve(sizeof(EnginePacket));
                buffers.run = state.reserve(sizeof(EngineRun));
                buffers.input = state.reserve(sizeof(TargetInputs));
                buffers.steps = state.reserve(sizeof(StepReceipt) * max_steps);
                buffers.lane_status = state.reserve(sizeof(EngineLaneStatus) * kTotalCores);
                buffers.batch_receipt = state.reserve(sizeof(EngineBatchReceipt));
                const auto packet_bytes = target_layer_packet_bytes();
                const auto layers = upload_target_layers(model.layers, image.coverage,
                                                         state.reserve(packet_bytes), packet_bytes);
                const auto launch = bind_target_launch(layers, prepared.inputs, buffers, image.coverage,
                                                       attach_draft(draft), rank, CommTransport::kHccsOneHop,
                                                       false, max_steps, position_limit);
                clear_device(buffers.lane_status, sizeof(EngineLaneStatus) * kTotalCores);
                clear_device(buffers.batch_receipt, sizeof(EngineBatchReceipt));
                clear_device(buffers.steps, sizeof(StepReceipt) * max_steps);
                upload_target_launch(launch, buffers);

                draft::HeadPacket head{};
                read_device(&head, draft.target_head, sizeof(head), "Read staged Target head");
                binding.target_logits = head.logits;
                binding.draft_logits = draft.draft_head.logits;
                host_log("Host::restore rank=%zu done", rank);
            });
            host_log("mesh_->synchronize(5000) start");
            mesh_->synchronize(5000);
            host_log("mesh_->synchronize(5000) done");
        } catch (...) {
            // Some ranks may still have a queued HC notice reset.
            host_log("Host::restore failure cleanup mesh_->synchronize(5000) start");
            try {
                mesh_->synchronize(5000);
                host_log("Host::restore failure cleanup mesh_->synchronize(5000) done");
            } catch (const std::exception &error) {
                host_log("Host::restore failure cleanup sync failed: %s", error.what());
            } catch (...) {
                host_log("Host::restore failure cleanup sync failed: unknown native error");
            }
            throw;
        }
        bound_ = restored;
        steps_ = max_steps;
        for (size_t rank = 0; rank < handles_.size(); ++rank) {
            const auto &buffers = bound_[rank].buffers;
            auto &h = handles_[rank];
            h.engine_pkt = buffers.packet;
            h.engine_run = buffers.run;
            h.target_inputs = buffers.input;
            out[rank] = h;
        }
        host_log("Host::restore return");
    }

    void zh_ctrl(int32_t prefill_flag) const
    {
        require_restored();
        const std::array<int32_t, 8> ctrl{1, 1, 0, 2, prefill_flag, 0, 0, 0};
        const ContextGuard caller;
        for (size_t rank = 0; rank < bound_.size(); ++rank) {
            mesh_->select(rank);
            write_device(bound_[rank].prepare[1], ctrl.data(), sizeof(ctrl), "Write ZH control");
        }
    }

    void zh_inputs(int32_t anchor, const int32_t *drafts, bool write_anchor) const
    {
        require_restored();
        std::array<int32_t, kSpecDraftTokens * 16> pending;
        pending.fill(-1);
        for (size_t k = 0; k < kSpecDraftTokens; ++k) pending[k * 16] = drafts[k];
        constexpr int32_t count = kSpecDraftTokens;
        const ContextGuard caller;
        for (size_t rank = 0; rank < bound_.size(); ++rank) {
            mesh_->select(rank);
            const auto &prepare = bound_[rank].prepare;
            write_device(prepare[0] + 4 * sizeof(int32_t), &count, sizeof(count), "Write ZH draft count");
            if (write_anchor)
                write_device(prepare[0] + 5 * sizeof(int32_t), &anchor, sizeof(anchor), "Write ZH anchor");
            write_device(prepare[2], pending.data(), sizeof(pending), "Write ZH pending drafts");
        }
    }

    AscK7HostReceipt receipt(int rank, uint32_t index) const
    {
        require_restored();
        const auto &binding = bound_.at(rank);
        if (index >= steps_) throw std::out_of_range("AgentX receipt step");
        const ContextGuard caller;
        mesh_->select(rank);
        StepReceipt raw{};
        read_device(&raw, binding.buffers.steps + index * sizeof(StepReceipt), sizeof(raw), "Read step receipt");
        AscK7HostReceipt result{};
        result.live = static_cast<uint32_t>(raw.live);
        result.position = raw.position;
        result.accepted = raw.accepted;
        result.can_draft = raw.can_draft;
        std::copy_n(raw.draft_tokens, kStepRows, result.draft_tokens);
        result.active_u_sum = raw.active_u_sum;
        result.active_rows = raw.active_rows;
        result.comm_fault_mask = raw.comm_fault_mask;
        return result;
    }

    bool logits_finite(int rank) const
    {
        require_restored();
        const auto &binding = bound_.at(rank);
        const ContextGuard caller;
        mesh_->select(rank);
        const auto finite = [](uint64_t address, size_t rows) {
            if (!address) throw std::runtime_error("Missing rank-local logits");
            std::vector<float> values(rows * draft::kVocabPerRank);
            read_device(values.data(), address, values.size() * sizeof(float), "Read rank-local logits");
            return std::all_of(values.begin(), values.end(), [](float x) { return std::isfinite(x); });
        };
        return finite(binding.target_logits, kStepRows) && finite(binding.draft_logits, kSpecDraftTokens);
    }

private:
    void require_restored() const
    {
        if (!steps_) throw std::logic_error("Restore AgentX before using the step buffers");
    }

    fs::path inputs_;
    fs::path lut_;
    bool tail_pipeline_;
    std::array<TargetCacheImage, kTpWorldSize> images_{};
    std::unique_ptr<PrimaryContextMesh> mesh_;
    StagedTargetRanks ranks_;  // Release the rank allocations before the peer mappings.
    std::array<AscK7RankHandles, kTpWorldSize> handles_{};
    std::array<BoundRank, kTpWorldSize> bound_{};
    uint32_t steps_{};
};

template <class Result, class Fn>
Result checked_call(const char *operation, Result failure, Fn &&fn) noexcept
{
    try { return fn(); }
    catch (const std::exception &error) { host_log("%s failed: %s", operation, error.what()); }
    catch (...) { host_log("%s failed: unknown native error", operation); }
    return failure;
}

Host &host(void *ctx)
{
    if (!ctx) throw std::invalid_argument("Missing C3 host context");
    return *static_cast<Host *>(ctx);
}

}  // namespace

extern "C" int __real_dsv41_upload_engram_ipc(const char *, uint32_t, const uint64_t *, uint64_t,
                                           uint64_t, uint64_t);
extern "C" aclError __real_aclrtMalloc(void **, size_t, aclrtMemMallocPolicy);
extern "C" aclError __real_aclrtMemcpy(void *, size_t, const void *, size_t, aclrtMemcpyKind);

extern "C" int __wrap_dsv41_upload_engram_ipc(const char *slab, uint32_t rank, const uint64_t *windows,
                                           uint64_t bytes, uint64_t offset, uint64_t bases)
{
    if (ipc_rank >= 0) host_log("dsv41_upload_engram_ipc rank=%u start", rank);
    const int rc = __real_dsv41_upload_engram_ipc(slab, rank, windows, bytes, offset, bases);
    if (ipc_rank >= 0) {
        ipc_engram_returned = rc == 0;
        host_log("dsv41_upload_engram_ipc rank=%u returned rc=%d", rank, rc);
    }
    return rc;
}

extern "C" aclError __wrap_aclrtMalloc(void **address, size_t bytes, aclrtMemMallocPolicy policy)
{
    const bool trace = ipc_rank >= 0 && ipc_engram_returned;
    if (trace) host_log("stage_ipc rank=%d post-Engram aclrtMalloc bytes=%zu start", ipc_rank, bytes);
    const auto rc = __real_aclrtMalloc(address, bytes, policy);
    if (trace) host_log("stage_ipc rank=%d post-Engram aclrtMalloc bytes=%zu returned rc=%d", ipc_rank, bytes, rc);
    return rc;
}

extern "C" aclError __wrap_aclrtMemcpy(void *dst, size_t capacity, const void *src, size_t bytes, aclrtMemcpyKind kind)
{
    const bool trace = ipc_rank >= 0 && ipc_engram_returned;
    if (trace) host_log("stage_ipc rank=%d post-Engram aclrtMemcpy bytes=%zu start", ipc_rank, bytes);
    const auto rc = __real_aclrtMemcpy(dst, capacity, src, bytes, kind);
    if (trace) host_log("stage_ipc rank=%d post-Engram aclrtMemcpy bytes=%zu returned rc=%d", ipc_rank, bytes, rc);
    return rc;
}

extern "C" void *asc_k7_host_create(const int32_t devices[8], const char *agentx_dir, const char *lut_path,
                                    int tail_pipeline)
{
    return checked_call<void *>("asc_k7_host_create", nullptr, [&]() -> void * {
        if (!devices || !agentx_dir || !*agentx_dir || !lut_path || !*lut_path)
            throw std::invalid_argument("Expected eight devices, an AgentX directory, and an activation LUT");
        IpcMesh::Devices ids;
        std::copy_n(devices, ids.size(), ids.begin());
        auto sorted = ids;
        std::sort(sorted.begin(), sorted.end());
        if (sorted.front() < 0 || std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end())
            throw std::invalid_argument("Expected eight distinct nonnegative device IDs");
        host_log("asc_k7_host_create start");
        auto *result = new Host(ids, agentx_dir, lut_path, tail_pipeline != 0);
        host_log("asc_k7_host_create return");
        return result;
    });
}

extern "C" int asc_k7_host_get_markov_handles(void *ctx, AscK7RankHandles out[8])
{
    return checked_call("asc_k7_host_get_markov_handles", -1, [&] {
        if (!out) throw std::invalid_argument("Missing Markov output handles");
        std::fill_n(out, kTpWorldSize, AscK7RankHandles{});
        host(ctx).markov_handles(out);
        return 0;
    });
}

extern "C" int asc_k7_host_restore_agentx(void *ctx, uint32_t max_steps, int32_t position_limit,
                                          AscK7RankHandles out[8])
{
    return checked_call("asc_k7_host_restore_agentx", -1, [&] {
        if (!out) throw std::invalid_argument("Missing AgentX output handles");
        std::fill_n(out, kTpWorldSize, AscK7RankHandles{});
        host(ctx).restore(max_steps, position_limit, out);
        return 0;
    });
}

extern "C" int asc_k7_host_set_zh_ctrl(void *ctx, int32_t prefill_flag)
{
    return checked_call("asc_k7_host_set_zh_ctrl", -1, [&] {
        host(ctx).zh_ctrl(prefill_flag);
        return 0;
    });
}

extern "C" int asc_k7_host_set_zh_inputs(void *ctx, int32_t anchor_tok, const int32_t drafts[7], int write_anchor)
{
    return checked_call("asc_k7_host_set_zh_inputs", -1, [&] {
        if (!drafts) throw std::invalid_argument("Missing ZH draft tokens");
        host(ctx).zh_inputs(anchor_tok, drafts, write_anchor != 0);
        return 0;
    });
}

extern "C" int asc_k7_host_read_receipt(void *ctx, int rank, uint32_t step_idx, AscK7HostReceipt *out)
{
    return checked_call("asc_k7_host_read_receipt", -1, [&] {
        if (!out) throw std::invalid_argument("Missing step receipt output");
        *out = {};
        *out = host(ctx).receipt(rank, step_idx);
        return 0;
    });
}

extern "C" int asc_k7_host_check_logits_finite(void *ctx, int rank)
{
    return checked_call("asc_k7_host_check_logits_finite", 0, [&] {
        return static_cast<int>(host(ctx).logits_finite(rank));
    });
}

extern "C" void asc_k7_host_destroy(void *ctx)
{
    if (!ctx) return;
    const ContextGuard caller;
    delete static_cast<Host *>(ctx);
}

#ifdef ASC_K7_PRIMARY_SMOKE
extern "C" int asc_k7_smoke_alloc(int32_t device, uint64_t value, uint64_t *address, uint64_t *context_address)
{
    return checked_call("asc_k7_smoke_alloc", -1, [&] {
        initialize_acl();
        const auto context = primary_context(device);
        void *buffer = nullptr;
        check(aclrtMalloc(&buffer, sizeof(value), ACL_MEM_MALLOC_HUGE_FIRST), "Allocate primary smoke buffer");
        try {
            write_device(reinterpret_cast<uint64_t>(buffer), &value, sizeof(value), "Upload primary smoke value");
        } catch (...) {
            aclrtFree(buffer);
            throw;
        }
        *address = reinterpret_cast<uint64_t>(buffer);
        *context_address = reinterpret_cast<uint64_t>(context);
        return 0;
    });
}

extern "C" int asc_k7_smoke_free(uint64_t address, uint64_t context)
{
    return checked_call("asc_k7_smoke_free", -1, [&] {
        const ContextGuard caller;
        check(aclrtSetCurrentContext(reinterpret_cast<aclrtContext>(context)), "Restore smoke primary context");
        check(aclrtFree(reinterpret_cast<void *>(address)), "Free primary smoke buffer");
        return 0;
    });
}
#endif
