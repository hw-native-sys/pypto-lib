#include "engine_host.hpp"
#include "host/reuse_trace.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <dlfcn.h>
#include <future>
#include <cstdio>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>

namespace dsv41_k7::runtime {
namespace {

void check(aclError status, const char *operation)
{
    if (status != ACL_SUCCESS)
        throw std::runtime_error(std::string(operation) + " ACL " + std::to_string(status));
}

template <typename T>
void read_device(T *host, uint64_t device, size_t count)
{
    const size_t bytes = count * sizeof(T);
    check(aclrtMemcpy(host, bytes, reinterpret_cast<const void *>(device), bytes, ACL_MEMCPY_DEVICE_TO_HOST),
          "Engine receipt readback");
}

void require_finite(uint64_t address, uint32_t rows)
{
    std::vector<float> logits(static_cast<size_t>(rows) * draft::kVocabPerRank);
    read_device(logits.data(), address, logits.size());
    if (std::any_of(logits.begin(), logits.end(), [](float value) { return !std::isfinite(value); }))
        throw std::runtime_error("Persistent engine produced nonfinite rank-local logits");
}

void validate_rank_batch(const EngineRankBatch &batch, uint32_t rank, bool profile)
{
    const auto &p = batch.launch.packet;
    const auto &r = batch.launch.run;
    const auto &s = batch.storage;
    // Re-run the binder's layer and prepare validation before any rank enters
    // the device. This also rejects an incomplete restored Target/Draft pair.
    bind_target_launch(batch.launch.layers, batch.launch.inputs, s, batch.coverage,
                       {p.draft_addr, p.lm_head_addr}, rank, static_cast<CommTransport>(p.comm_transport),
                       profile, r.step_limit, r.position_limit);
    if (p.version != kAbiVersion || p.rank != rank || p.world_size != kTpWorldSize ||
        p.num_layers != kTargetLayers || p.profile_flags != static_cast<uint32_t>(profile) ||
        p.layers_addr != s.layers || p.receipt_addr != s.steps || p.trace_buf_addr != s.trace ||
        p.trace_cap_per_core != s.trace_cap_per_core || r.lane_status != s.lane_status ||
        r.batch_receipt != s.batch_receipt || r.step_limit < 1 || r.step_limit > kMaxPersistentSteps ||
        !batch.target_logits || !batch.draft_logits)
        throw std::invalid_argument("Incomplete or inconsistent persistent packet for rank " + std::to_string(rank));
    if (profile && (!s.trace || s.trace_cap_per_core < r.step_limit * kEngineTraceReservePerStep))
        throw std::invalid_argument("Missing Mode B trace capacity");
    if (!profile && (s.trace || s.trace_cap_per_core))
        throw std::invalid_argument("Mode A trace must be disabled");
    for (const auto address : {s.layers, s.packet, s.run, s.input, s.steps, s.lane_status, s.batch_receipt,
                               p.draft_addr, p.lm_head_addr}) {
        if (!address || address % 64) throw std::invalid_argument("Missing aligned rank launch buffer");
    }
}

void validate_result(const EngineRankResult &out, uint32_t expected_steps, bool profile, bool direct)
{
    if (out.batch.steps != expected_steps || !std::isfinite(out.span_ms) || out.span_ms <= 0.f)
        throw std::runtime_error("Persistent batch did not complete the requested steady-state steps");
    const auto expected_hc = direct ? expected_steps * 2 * kTargetLayers : 0;
    for (const auto &lane : out.lanes) {
        if (lane.retired != 1 || lane.fault != 0 || lane.hc_fused_hits != expected_hc ||
            (profile ? lane.trace_count == 0 : lane.trace_count != 0))
            throw std::runtime_error("Persistent batch has a lane or profiling fault");
    }
    for (const auto &step : out.steps) {
        if (step.active_rows != kStepRows || step.position <= 16000 || step.accepted < 1 ||
            step.accepted > kStepRows || step.comm_fault_mask || step.active_u_sum < kTargetLayers ||
            step.active_u_sum > kTargetLayers * kStepRows * kTargetTopK)
            throw std::runtime_error("Persistent batch missed S8 or reported an invalid step receipt");
    }
}

void validate_source_trace(const EngineRankResult &out, uint32_t stride, uint32_t steps, uint32_t rank, bool onehop)
{
    using WindowJobs = std::array<std::array<uint32_t, kNumClusters>, std::size(kSourceLayers)>;
    WindowJobs cube_jobs{}, vector_jobs{};
    for (size_t lane = 0; lane < out.lanes.size(); ++lane) {
        const auto count = out.lanes[lane].trace_count;
        if (count > stride) throw std::runtime_error("Invalid Mode B trace extent");
        std::array<uint32_t, std::size(kSourceLayers)> scans{}, remaps{};
        const size_t cluster = lane < kNumClusters ? lane : (lane - kNumClusters) / kAivPerCluster;
        std::array<uint32_t, kTargetLayers> gathers{}, source_completions{};
        std::array<ReuseStreamTrace, kTargetLayers> reuse_front{};
        std::array<uint32_t, 2 * kTargetLayers> pulls{}, leases{};
        uint32_t ring_done = 0, ring_published = 0;
        for (uint32_t event = 0; event < count; ++event) {
            const auto &entry = out.trace[lane * stride + event];
            const auto layer = entry.layer_or_meta & 0xff;
            const auto path = entry.layer_or_meta >> 8;
            if (onehop && entry.stage_id == kStageHcAgReceive) {
                if (lane != 3 || layer != kTargetLayers - 1 || path != 1)
                    throw std::runtime_error("Unexpected Target HC80 terminal owner or layer");
                ++ring_done;
            }
            if (onehop && entry.stage_id == kStageHcRsPublish) {
                const auto publisher = path == 0 ? 3u : 39u;
                const int expected_layer = static_cast<int>(ring_published % kTargetLayers);
                if (path > 1 || lane != publisher || layer != expected_layer)
                    throw std::runtime_error("Unexpected Target HC80 Ready owner, half, or layer");
                ++ring_published;
            }
            if (entry.stage_id == kStageHcOneHopPull || entry.stage_id == kStageHcOneHopLease) {
                if (!onehop || layer >= kTargetLayers || path > 1)
                    throw std::runtime_error("Unexpected one-hop trace event");
                auto &counts = entry.stage_id == kStageHcOneHopPull ? pulls : leases;
                ++counts[2 * layer + path];
                continue;
            }
            if (onehop && reuse_mla(layer) &&
                (entry.stage_id == kStageMk1Gather || entry.stage_id == kStageMk1Attend ||
                 entry.stage_id == kStageMk1Back ||
                 (entry.stage_id == kStageMlaFrontV7 && path == 0xd0) ||
                 (entry.stage_id == kStageHcCoeff && path == 0xd9))) {
                reuse_front[layer].record(lane, entry);
                if (entry.stage_id == kStageMk1Gather) ++gathers[layer];
                continue;
            }
            if (entry.stage_id == kStageMk1Gather) {
                if (layer >= kTargetLayers) throw std::runtime_error("Invalid Mode B Q-A/KV layer");
                const bool primed = h1_primes_target_layer(layer) &&
                    (onehop || cluster < comm::kHcProjectionAic);
                if (path != (primed ? 0x65 : 0x60))
                    throw std::runtime_error("Unexpected Mode B Q-A/KV path for rank " + std::to_string(rank) +
                        " lane " + std::to_string(lane) + " layer " + std::to_string(layer));
                ++gathers[layer];
                continue;
            }
            // The non-Reuse S8 completion is not a Window job. Keep the
            // original 0x80..0x9f job and role checks intact below.
            if (onehop && entry.stage_id == kStageMk1Attend && (path == 0xa4 || path == 0xaf)) {
                if (path != 0xa4 || layer >= kTargetLayers || reuse_mla(layer) || !entry.dur_ticks)
                    throw std::runtime_error("Unexpected Source S8 fallback or layer");
                ++source_completions[layer];
                continue;
            }
            const bool window = entry.stage_id == kStageMk1Attend && (path & 0x80);
            if (!window && entry.stage_id != kStageSourceScan && entry.stage_id != kStageSourceRemap) continue;
            const auto found = std::find(std::begin(kSourceLayers), std::end(kSourceLayers), layer);
            if (found == std::end(kSourceLayers)) throw std::runtime_error("Unexpected Source trace layer");
            const auto slot = found - std::begin(kSourceLayers);
            if (window) {
                const auto job = path & 0x7f;
                if (job >= kNumClusters || (lane >= kNumClusters && (lane - kNumClusters) % kAivPerCluster))
                    throw std::runtime_error("Invalid Source/Window job or vector role");
                ++(lane < kNumClusters ? cube_jobs : vector_jobs)[slot][job];
            } else {
                if (path != 1) throw std::runtime_error("Mode B Source missed long scan or sharded publication");
                ++(entry.stage_id == kStageSourceScan ? scans : remaps)[slot];
            }
        }
        for (size_t source = 0; source < scans.size(); ++source)
            if (scans[source] != steps || remaps[source] != steps)
                throw std::runtime_error("Mode B Source coverage is incomplete");
        for (size_t layer = 0; layer < gathers.size(); ++layer)
            if (gathers[layer] != steps || (onehop && reuse_mla(layer) && !reuse_front[layer].complete(steps)))
                throw std::runtime_error("Incomplete Mode B Q-A/KV gathers for rank " + std::to_string(rank) +
                    " lane " + std::to_string(lane) + " layer " + std::to_string(layer));
        if (onehop) {
            for (size_t layer = 0; layer < kTargetLayers; ++layer)
                if (source_completions[layer] != (reuse_mla(layer) ? 0u : steps))
                    throw std::runtime_error("Incomplete Source S8 completion for lane " + std::to_string(lane) +
                                             " layer " + std::to_string(layer));
            const bool receiver = lane >= kNumClusters;
            const bool owner = false;
            const auto expected_publish = lane == 3 || lane == 39 ? kTargetLayers * steps : 0;
            if (ring_done != (lane == 3 ? steps : 0) || ring_published != expected_publish)
                throw std::runtime_error("Missing Target HC80 Ready or terminal confirmation");
            for (size_t boundary = 0; boundary < pulls.size(); ++boundary)
                if (pulls[boundary] != (receiver ? steps : 0) || leases[boundary] != (owner ? steps : 0))
                    throw std::runtime_error("Incomplete Mode B one-hop pull or lease for rank " +
                        std::to_string(rank) + " lane " + std::to_string(lane) +
                        " boundary " + std::to_string(boundary) +
                        " pull " + std::to_string(pulls[boundary]) + "/" + std::to_string(receiver ? steps : 0) +
                        " lease " + std::to_string(leases[boundary]) + "/" + std::to_string(owner ? steps : 0));
        }
    }
    for (size_t source = 0; source < cube_jobs.size(); ++source)
        for (int job = 0; job < kNumClusters; ++job)
            if (cube_jobs[source][job] != steps || vector_jobs[source][job] != steps)
                throw std::runtime_error("Source/Window job was skipped or duplicated");
}

// SDMA uses a separate stream so reading progress never queues behind the
// resident kernel. A failed probe must not hold up the other ranks.
void dump_stalled_lanes(const EngineMesh &mesh, const EngineBatches &ranks)
{
    constexpr const char *names[] = {
        "unreached", "entry/Mix", "prepare", "Engram", "attention_HC", "attention",
        "Source_projection", "Source_plan/Mix", "Source_ScoresReady", "Source_peer_epoch",
        "Source_remap", "O-B_producer_ready", "H0", "FFN_HC", "MoE_shared",
        "MoE_router", "MoE_leaf/U", "MoE_W13", "MoE_W2", "MoE_W2_Free",
        "H1", "HC_transport/epoch", "HC_consumers/epoch", "HC_credit/epoch",
        "Draft_tail", "step/Mix", "retired", "MoE_ticket/epoch", "H1_qkv_prefetch", "W2_stripe_publish", "O-B_FFTS_group",
    };
    std::fputs("Persistent warmup watchdog: collecting rank/lane progress on independent SDMA streams\n", stderr);
    std::fflush(stderr);
    std::array<std::future<void>, kTpWorldSize> probes;
    for (uint32_t rank = 0; rank < ranks.size(); ++rank) {
        probes[rank] = std::async(std::launch::async, [&, rank] {
            try {
                mesh.select(rank);
                aclrtStream stream{};
                check(aclrtCreateStream(&stream), "Create watchdog probe stream");
                void *buffer{};
                constexpr auto bytes = sizeof(EngineLaneStatus) * kTotalCores;
                const auto allocation = aclrtMallocHost(&buffer, bytes);
                if (allocation != ACL_SUCCESS) {
                    aclrtDestroyStream(stream);
                    check(allocation, "Allocate watchdog host buffer");
                }
                const auto rc = aclrtMemcpyAsync(buffer, bytes,
                    reinterpret_cast<const void *>(ranks[rank].storage.lane_status), bytes,
                    ACL_MEMCPY_DEVICE_TO_HOST, stream);
                if (rc != ACL_SUCCESS) {
                    aclrtFreeHost(buffer);
                    aclrtDestroyStream(stream);
                    check(rc, "Enqueue watchdog SDMA read");
                }
                // If the driver cannot retire the DMA, its backing remains
                // valid until this diagnostic process is torn down.
                check(aclrtSynchronizeStreamWithTimeout(stream, 240), "Watchdog SDMA read");
                const auto *lanes = static_cast<const EngineLaneStatus *>(buffer);
                std::map<uint64_t, std::string> groups;
                for (int lane = 0; lane < kTotalCores; ++lane) {
                    auto &list = groups[lanes[lane].progress];
                    if (!list.empty()) list += ',';
                    list += std::to_string(lane);
                }
                for (const auto &[value, lanes_at_point] : groups) {
                    const auto phase = value >> 56;
                    auto flag = static_cast<uint32_t>(value);
                    const auto ticket_epoch = phase == static_cast<uint64_t>(EnginePhasePoint::kMoeTicket)
                        ? flag >> 12 : 0;
                    if (ticket_epoch) flag &= 0xfff;
                    std::fprintf(stderr, "STALLED_LANES rank=%u step=%llu layer=%llu stage=%s flag=%u ticket_epoch=%u lanes=%s\n",
                        rank, static_cast<unsigned long long>((value >> 48) & 255),
                        static_cast<unsigned long long>((value >> 40) & 255),
                        phase < std::size(names) ? names[phase] : "unknown",
                        flag, ticket_epoch, lanes_at_point.c_str());
                }
                std::fflush(stderr);
                aclrtFreeHost(buffer);
                aclrtDestroyStream(stream);
            } catch (const std::exception &error) {
                std::fprintf(stderr, "STALLED_LANES rank=%u readback_error=%s\n", rank, error.what());
                std::fflush(stderr);
            }
        });
    }
    for (auto &probe : probes) probe.get();
}

void enqueue_ranks(const EngineMesh &mesh, const EngineLibrary &library,
                   const std::array<EngineRankBatch, kTpWorldSize> &ranks,
                   const std::array<std::unique_ptr<GraphTimerA5>, kTpWorldSize> &timers,
                   std::array<EngineRankResult, kTpWorldSize> &results)
{
    using Clock = std::chrono::steady_clock;
    std::mutex mutex;
    std::condition_variable gate;
    size_t ready = 0;
    bool release = false;
    bool cancel = false;
    bool armed = false;
    Clock::time_point start;
    std::array<std::exception_ptr, kTpWorldSize> context_errors{};
    std::array<std::future<void>, kTpWorldSize> workers;
    try {
        for (uint32_t rank = 0; rank < ranks.size(); ++rank) {
            workers[rank] = std::async(std::launch::async, [&, rank] {
                try {
                    mesh.select(rank);
                } catch (...) {
                    context_errors[rank] = std::current_exception();
                }
                {
                    std::unique_lock<std::mutex> lock(mutex);
                    ++ready;
                    gate.notify_all();
                    gate.wait(lock, [&] { return release; });
                    if (cancel) return;
                }
                const auto stream = mesh.stream(rank);
                check(timers[rank]->begin(stream), "Record persistent begin");
                const auto offset = Clock::now() - start;
                results[rank].launch_offset_us = std::chrono::duration<double, std::micro>(offset).count();
                library.enqueue(ranks[rank].storage, stream);
                check(timers[rank]->end(stream), "Record persistent end");
            });
        }
        {
            std::unique_lock<std::mutex> lock(mutex);
            gate.wait(lock, [&] { return ready == ranks.size(); });
            for (const auto &error : context_errors)
                if (error) std::rethrow_exception(error);
            start = Clock::now();
            armed = true;
            release = true;
        }
        gate.notify_all();
        for (auto &worker : workers) worker.get();
    } catch (...) {
        {
            std::lock_guard<std::mutex> lock(mutex);
            cancel = true;
            release = true;
        }
        gate.notify_all();
        for (auto &worker : workers)
            if (worker.valid()) worker.wait();
        if (armed) {
            try { throw; }
            catch (const std::exception &error) {
                std::fprintf(stderr, "Parallel persistent launch failed: %s\n", error.what());
                std::fflush(stderr);
            } catch (...) {}
            mesh.abort_streams();
        }
        throw;
    }
}

}  // namespace

GraphTimerA5::GraphTimerA5()
{
    const auto first = aclrtCreateEventExWithFlag(&begin_, ACL_EVENT_TIME_LINE);
    if (first != ACL_SUCCESS) throw std::runtime_error("ACL begin event returned " + std::to_string(first));
    const auto second = aclrtCreateEventExWithFlag(&end_, ACL_EVENT_TIME_LINE);
    if (second != ACL_SUCCESS) {
        aclrtDestroyEvent(begin_);
        throw std::runtime_error("ACL end event returned " + std::to_string(second));
    }
}

GraphTimerA5::~GraphTimerA5()
{
    aclrtDestroyEvent(end_);
    aclrtDestroyEvent(begin_);
}

aclError GraphTimerA5::begin(aclrtStream stream) const { return aclrtRecordEvent(begin_, stream); }
aclError GraphTimerA5::end(aclrtStream stream) const { return aclrtRecordEvent(end_, stream); }

aclError GraphTimerA5::elapsed_ms(float* ms) const
{
    const auto status = aclrtSynchronizeEvent(end_);
    if (status != ACL_SUCCESS) return status;
    return aclrtEventElapsedTime(ms, begin_, end_);
}

EngineMesh::EngineMesh(const IpcMesh::Devices &devices, size_t window_bytes)
{
    if (std::set<int32_t>(devices.begin(), devices.end()).size() != devices.size())
        throw std::invalid_argument("Expected eight distinct allocated physical devices");
    check(aclrtGetCurrentContext(&previous_), "Read current ACL context");
    try {
        std::array<std::future<void>, kTpWorldSize> workers;
        for (size_t rank = 0; rank < devices.size(); ++rank) {
            workers[rank] = std::async(std::launch::async, [&, rank] {
                check(aclrtCreateContext(&contexts_[rank], devices[rank]), "Create rank ACL context");
                select(rank);
                check(aclrtCreateStream(&streams_[rank]), "Create rank ACL stream");
            });
        }
        std::exception_ptr first_error;
        for (auto &worker : workers) {
            if (!worker.valid()) continue;
            try {
                worker.get();
            } catch (...) {
                if (!first_error) first_error = std::current_exception();
            }
        }
        if (first_error) std::rethrow_exception(first_error);
        if (previous_) check(aclrtSetCurrentContext(previous_), "Restore current ACL context");
        windows_ = std::make_unique<IpcMesh>(devices, contexts_, window_bytes);
    } catch (...) {
        release();
        throw;
    }
}

EngineMesh::~EngineMesh() { release(); }

void EngineMesh::select(uint32_t rank) const
{
    check(aclrtSetCurrentContext(contexts_.at(rank)), "Select engine rank ACL context");
}

void EngineMesh::synchronize(int32_t timeout_ms) const
{
    windows_->rank_barrier(streams_, timeout_ms);
}

void EngineMesh::abort_streams() const noexcept
{
    for (size_t rank = 0; rank < streams_.size(); ++rank) {
        if (!contexts_[rank] || !streams_[rank] || aclrtSetCurrentContext(contexts_[rank]) != ACL_SUCCESS)
            continue;
        const auto status = aclrtStreamAbort(streams_[rank]);
        if (status != ACL_SUCCESS)
            std::fprintf(stderr, "Persistent stream abort rank=%zu ACL=%d\n", rank, status);
    }
}

void EngineMesh::release() noexcept
{
    const auto sync_rank = [&](size_t rank) {
        if (contexts_[rank] && streams_[rank] && aclrtSetCurrentContext(contexts_[rank]) == ACL_SUCCESS)
            aclrtSynchronizeStreamWithTimeout(streams_[rank], 1000);
    };
    std::array<std::future<void>, kTpWorldSize> sync_workers;
    for (size_t rank = 0; rank < contexts_.size(); ++rank) {
        try {
            sync_workers[rank] = std::async(std::launch::async, [&, rank] { sync_rank(rank); });
        } catch (...) {
            sync_rank(rank);
        }
    }
    for (auto &worker : sync_workers) {
        if (worker.valid()) worker.wait();
    }
    windows_.reset();
    const auto destroy_rank = [&](size_t rank) {
        if (!contexts_[rank] || aclrtSetCurrentContext(contexts_[rank]) != ACL_SUCCESS) return;
        if (streams_[rank]) {
            aclrtDestroyStream(streams_[rank]);
            streams_[rank] = nullptr;
        }
        aclrtDestroyContext(contexts_[rank]);
        contexts_[rank] = nullptr;
    };
    std::array<std::future<void>, kTpWorldSize> destroy_workers;
    for (size_t rank = 0; rank < contexts_.size(); ++rank) {
        try {
            destroy_workers[rank] = std::async(std::launch::async, [&, rank] { destroy_rank(rank); });
        } catch (...) {
            destroy_rank(rank);
        }
    }
    for (auto &worker : destroy_workers) {
        if (worker.valid()) worker.wait();
    }
    if (previous_) aclrtSetCurrentContext(previous_);
}

EngineLibrary::EngineLibrary(const std::filesystem::path &path, bool profile) : profile_(profile)
{
    handle_ = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!handle_) throw std::runtime_error(dlerror());
    const auto abi = reinterpret_cast<uint32_t (*)()>(dlsym(handle_, "dsv41_k7_engine_abi"));
    launch_ = reinterpret_cast<Launch>(dlsym(handle_, profile ? "launch_dspark_k7_B" : "launch_dspark_k7_A"));
    build_markov_ = reinterpret_cast<BuildMarkov>(dlsym(handle_, "launch_dspark_k7_markov_table"));
    if (!abi || abi() != kAbiVersion || !launch_ || !build_markov_) {
        dlclose(handle_);
        throw std::runtime_error("Engine library ABI or compiled mode does not match");
    }
}

EngineLibrary::~EngineLibrary() { dlclose(handle_); }

void EngineLibrary::enqueue(const TargetRunBuffers &b, aclrtStream stream) const
{
    check(launch_(reinterpret_cast<const EnginePacket *>(b.packet), reinterpret_cast<const EngineRun *>(b.run),
                  reinterpret_cast<const TargetInputs *>(b.input), stream), "Launch persistent engine");
}

void EngineLibrary::build_markov_table(uint64_t previous, uint64_t weights, uint64_t output, aclrtStream stream) const
{
    if (profile_) throw std::logic_error("Build the common Markov table with the Mode A image");
    check(build_markov_(reinterpret_cast<void*>(previous), reinterpret_cast<void*>(weights),
                        reinterpret_cast<void*>(output), stream), "Launch exact Markov table builder");
}

EnginePhase run_engine_batch(const EngineMesh &mesh, const EngineLibrary &library,
                            const EngineBatches &ranks, int32_t timeout_ms, const RejectedTrace &rejected_trace)
{
    const bool profile = library.profile();
    const uint32_t expected_steps = ranks[0].launch.run.step_limit;
    const bool onehop = ranks[0].launch.packet.comm_transport == static_cast<uint32_t>(CommTransport::kHccsOneHop);
    const bool direct = onehop || ranks[0].launch.packet.comm_transport == static_cast<uint32_t>(CommTransport::kHccsHc640Direct);
    for (uint32_t rank = 0; rank < ranks.size(); ++rank) {
        validate_rank_batch(ranks[rank], rank, profile);
        if (ranks[rank].launch.run.step_limit != expected_steps ||
            ranks[rank].launch.run.position_limit != ranks[0].launch.run.position_limit ||
            ranks[rank].launch.packet.comm_transport != ranks[0].launch.packet.comm_transport)
            throw std::invalid_argument("All ranks must use the same persistent batch and transport");
    }

    std::array<std::unique_ptr<GraphTimerA5>, kTpWorldSize> timers;
    const auto reset_timers = [&]() noexcept {
        for (uint32_t rank = 0; rank < ranks.size(); ++rank) {
            if (!timers[rank]) continue;
            try { mesh.select(rank); } catch (...) {}
            timers[rank].reset();
        }
    };
    std::array<EngineRankResult, kTpWorldSize> results{};
    try {
        for (uint32_t rank = 0; rank < ranks.size(); ++rank) {
            mesh.select(rank);
            const auto &storage = ranks[rank].storage;
            const auto clear = [](uint64_t address, size_t bytes) {
                check(aclrtMemset(reinterpret_cast<void *>(address), bytes, 0, bytes), "Clear engine receipt");
            };
            clear(storage.lane_status, sizeof(EngineLaneStatus) * kTotalCores);
            clear(storage.batch_receipt, sizeof(EngineBatchReceipt));
            clear(storage.steps, sizeof(StepReceipt) * expected_steps);
            upload_target_launch(ranks[rank].launch, storage);
            timers[rank] = std::make_unique<GraphTimerA5>();
        }
        enqueue_ranks(mesh, library, ranks, timers, results);
        mesh.synchronize(ranks.front().launch.run.watchdog ? 1400 : timeout_ms);
        for (uint32_t rank = 0; rank < ranks.size(); ++rank) {
            mesh.select(rank);
            const auto &in = ranks[rank];
            auto &out = results[rank];
            check(timers[rank]->elapsed_ms(&out.span_ms), "Read persistent ACL span");
            read_device(&out.batch, in.storage.batch_receipt, 1);
            read_device(out.lanes.data(), in.storage.lane_status, out.lanes.size());
            out.steps.resize(expected_steps);
            read_device(out.steps.data(), in.storage.steps, out.steps.size());
            validate_result(out, expected_steps, profile, direct);
            require_finite(in.target_logits, kStepRows);
            require_finite(in.draft_logits, kSpecDraftTokens);
            if (profile) {
                out.trace.resize(out.lanes.size() * in.storage.trace_cap_per_core);
                read_device(out.trace.data(), in.storage.trace, out.trace.size());
            }
        }
    } catch (...) {
        if (ranks.front().launch.run.watchdog) {
            try { dump_stalled_lanes(mesh, ranks); } catch (...) {}
        } else {
            try { mesh.synchronize(timeout_ms); } catch (...) {}
        }
        reset_timers();
        throw;
    }
    reset_timers();
    if (profile && direct) {
        try {
            for (uint32_t rank = 0; rank < ranks.size(); ++rank)
                validate_source_trace(results[rank], ranks[rank].storage.trace_cap_per_core, expected_steps, rank, onehop);
        } catch (const std::runtime_error &error) {
            if (rejected_trace) {
                try { rejected_trace(results, error.what()); }
                catch (const std::exception &save) {
                    std::fprintf(stderr, "Cannot save rejected Mode B trace: %s\n", save.what());
                }
            }
            throw;
        }
    }
    return results;
}
}  // namespace dsv41_k7::runtime

extern "C" uint32_t dsv41_k7_engine_abi() { return dsv41_k7::kAbiVersion; }
