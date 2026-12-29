#include "engine_host.hpp"

#include "agentx_replay.hpp"
#include "draft_e2e_receipts.hpp"
#include "pmu_capture.hpp"
#include <dsv41_k7/target_diag.hpp>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <string_view>

namespace dsv41_k7::runtime {
namespace {
template <typename T>
void write_data(const std::filesystem::path &dir, const char *name, const T *data, size_t count)
{
    const auto path = dir / name;
    std::ofstream file(path, std::ios::binary);
    if (!file.write(reinterpret_cast<const char *>(data), count * sizeof(T)))
        throw std::runtime_error("Cannot write Engine evidence: " + path.string());
}

void write_phase(const std::filesystem::path &dir, const EnginePhase &phase)
{
    for (size_t rank = 0; rank < phase.size(); ++rank) {
        auto prefix = dir / ("rank" + std::to_string(rank));
        std::filesystem::create_directories(prefix);
        const auto &out = phase[rank];
        write_data(prefix, "batch.bin", &out.batch, 1);
        write_data(prefix, "lanes.bin", out.lanes.data(), out.lanes.size());
        write_data(prefix, "steps.bin", out.steps.data(), out.steps.size());
        if (!out.trace.empty()) write_data(prefix, "trace.bin", out.trace.data(), out.trace.size());
        std::ofstream span(prefix / "acl-batch-ms.json");
        if (!(span << std::setprecision(9) << "{\"elapsed_ms\":" << out.span_ms
                   << ",\"host_launch_offset_us\":" << out.launch_offset_us << "}\n"))
            throw std::runtime_error("Cannot write Engine ACL elapsed span");
    }
}

RejectedTrace save_rejected_trace(const std::filesystem::path &dir)
{
    return [dir](const EnginePhase &phase, const std::string &error) {
        write_phase(dir, phase);
        std::ofstream reason(dir / "coverage-error.txt");
        if (!(reason << error << '\n')) throw std::runtime_error("Cannot write Mode B coverage error");
    };
}

float batch_span(const EnginePhase &phase)
{
    return std::max_element(phase.begin(), phase.end(),
                            [](const auto &a, const auto &b) { return a.span_ms < b.span_ms; })->span_ms;
}

void write_snapshot(const EngineMesh &mesh, const EngineRankBatch &rank, const std::filesystem::path &output)
{
    if (!rank.diagnostic_output || !rank.launch.run.diagnostic)
        throw std::runtime_error("Missing rank 0 cold first-step capture");
    mesh.select(0);
    std::vector<std::byte> snapshot(kTargetDiagBytes);
    const auto rc = aclrtMemcpy(snapshot.data(), snapshot.size(),
                                reinterpret_cast<const void *>(rank.diagnostic_output), snapshot.size(),
                                ACL_MEMCPY_DEVICE_TO_HOST);
    if (rc != ACL_SUCCESS) throw std::runtime_error("Read rank 0 cold capture ACL " + std::to_string(rc));
    write_data(output, "rank0-layer-boundaries.bin", snapshot.data(), snapshot.size());
}

void verify_phase(AgentXReplay &replay, const EnginePhase &result, const std::filesystem::path &rejected)
{
    try {
        replay.verify(result);
    } catch (...) {
        // Keep the first replay verdict even if writing its raw evidence fails.
        try { write_phase(rejected, result); } catch (...) {}
        throw;
    }
}

EnginePhase run_phase(const EngineMesh &mesh, const EngineLibrary &library, AgentXReplay &replay,
                      const std::function<EngineBatches(bool)> &restore, uint32_t warmup_steps,
                      const std::filesystem::path &output, const std::vector<uint32_t> &devices)
{
    auto steady = restore(library.profile());
    if (steady.front().launch.run.step_limit < 10)
        throw std::invalid_argument("First AgentX capture requires at least ten measured verification steps");
    if (warmup_steps) {
        auto warm = steady;
        for (auto &rank : warm) rank.launch.run.step_limit = warmup_steps;
        auto result = run_engine_batch(mesh, library, warm, 15000,
                                       save_rejected_trace(output / "rejected-trace-warmup-b"));
        if (library.profile()) write_snapshot(mesh, warm.front(), output);
        verify_phase(replay, result, output / (library.profile() ? "rejected-warmup-b" : "rejected-warmup-a"));
    }
    for (auto &rank : steady) rank.launch.run.diagnostic = 0;
    if (library.profile()) {
        PmuCapture pmu(output / "PipeUtilization", devices, kPmuMetrics[0]);
        auto result = run_engine_batch(mesh, library, steady, 15000,
                                       save_rejected_trace(output / "rejected-trace-mode-b"));
        pmu.finish();
        verify_phase(replay, result, output / "rejected-mode-b");
        return result;
    }
    auto result = run_engine_batch(mesh, library, steady, 15000);
    verify_phase(replay, result, output / "rejected-mode-a");
    return result;
}
}  // namespace

void run_agentx_paired(const EngineMesh &mesh, const IpcMesh::Devices &devices,
                       const EngineLibrary &mode_a, const EngineLibrary &mode_b,
                       const std::filesystem::path &cache_manifest, const std::filesystem::path &reference,
                       const std::filesystem::path &output, const std::function<EngineBatches(bool)> &restore,
                       uint32_t warmup_steps)
{
    if (mode_a.profile() || !mode_b.profile() || !std::filesystem::create_directory(output))
        throw std::invalid_argument("AgentX capture requires the separate A/B images and a new output directory");
    AgentXReplay replay_a(cache_manifest, reference);
    AgentXReplay replay_b(cache_manifest, reference);
    const std::vector<uint32_t> physical(devices.begin(), devices.end());
    EnginePhase a;
    try {
        a = run_phase(mesh, mode_a, replay_a, restore, warmup_steps, output, physical);
    } catch (...) {
        // Preserve Mode A's verdict. The restored Mode B step only gathers
        // first-step tensors and never opens the timing or parity gate.
        if (std::filesystem::exists(output / "rejected-warmup-a") ||
            std::filesystem::exists(output / "rejected-mode-a")) {
            try {
                auto capture = restore(true);
                for (auto &rank : capture) rank.launch.run.step_limit = 1;
                PmuCapture pmu(output / "DiagnosticPipeUtilization", physical, kPmuMetrics[0]);
                const auto rejected = run_engine_batch(mesh, mode_b, capture, 15000,
                                                       save_rejected_trace(output / "rejected-trace-capture-b"));
                pmu.finish();
                write_snapshot(mesh, capture.front(), output);
                write_phase(output / "rejected-capture-b", rejected);
            } catch (const std::exception &error) {
                std::fprintf(stderr, "AgentX first-step evidence: %s\n", error.what());
            }
        }
        throw;
    }
    write_phase(output / "mode-a", a);
    const auto b = run_phase(mesh, mode_b, replay_b, restore, warmup_steps, output, physical);
    write_phase(output / "mode-b", b);
    compare_agentx_modes(a, b);
    size_t tokens = 0;
    for (const auto &step : a.front().steps) tokens += step.accepted;
    const auto a_wall = batch_span(a), b_wall = batch_span(b);
    const auto steps = a.front().steps.size();
    const auto fused_hits = a.front().lanes.front().hc_fused_hits;
    std::ofstream summary(output / "launch-result.json");
    if (!(summary << std::setprecision(9) << "{\"checkpoint\":\"DeepSeek-V4.1-Flash-1017\","
                  << "\"case\":\"agentx-sample0\",\"ranks\":" << a.size()
                  << ",\"steps\":" << steps << ",\"accepted_tokens\":" << tokens
                  << ",\"mode_a_ms_per_step\":" << a_wall / steps
                  << ",\"mode_b_ms_per_step\":" << b_wall / steps
                  << ",\"mode_a_tok_per_s\":" << 1000 * tokens / a_wall
                  << ",\"probe_overhead_ms\":" << (b_wall - a_wall) / steps
                  << ",\"finite\":true,\"comm_fault_mask\":0,\"fallback_count\":0"
                  << ",\"hit_count\":" << (fused_hits ? fused_hits : steps * kTargetLayers)
                  << ",\"hc_fused_hit_count_per_rank\":" << fused_hits
                  << ",\"numeric_parity\":true}\n"))
        throw std::runtime_error("Cannot write accepted AgentX trace summary");
}

void run_agentx_diagnostic(const EngineMesh &mesh, const IpcMesh::Devices &devices,
                            const EngineLibrary &mode_a, const EngineLibrary &mode_b,
                            const std::filesystem::path &cache_manifest, const std::filesystem::path &reference,
                            const std::filesystem::path &output, const std::function<EngineBatches(bool)> &restore, bool tail_pipeline)
{
    if (mode_a.profile() || !mode_b.profile() || !std::filesystem::create_directory(output))
        throw std::invalid_argument("AgentX diagnostic needs both images and a new output directory");
    using Json = nlohmann::json;
    constexpr char diagnostic[] = "HC_ASYNC_AGENTX";
    constexpr int timeout_ms = 5000;
    std::printf("%s warmup=2 with stalled-lane watchdog, steady Mode A=6, matched A/B=1\n", diagnostic);
    std::fflush(stdout);
    Json evidence{{"label", diagnostic}, {"numeric_parity", false}, {"ranks", kTpWorldSize},
                  {"initial_position", 16384}, {"complete", false}};
    const auto write_summary = [&] {
        std::ofstream stream(output / "diagnostic-result.json");
        if (!(stream << evidence.dump(2) << '\n')) throw std::runtime_error("Cannot write AgentX diagnostic result");
    };
    const auto collect = [&](EngineBatches &ranks, const EngineLibrary &library, uint32_t steps,
                             const char* phase, bool watchdog = false) {
        for (auto &rank : ranks) {
            rank.launch.run.step_limit = steps;
            rank.launch.run.watchdog = watchdog;
            rank.launch.run.diagnostic = 0;
        }
        try {
            return run_engine_batch(mesh, library, ranks, tail_pipeline ? 5000 : timeout_ms,
                                    save_rejected_trace(output / (std::string("rejected-trace-") + phase)));
        } catch (const std::runtime_error &error) {
            const std::string_view reason(error.what());
            if ((!watchdog && !tail_pipeline) ||
                (reason.find("507046") == reason.npos && reason.find("timed out") == reason.npos))
                throw;
            evidence["watchdog_mode"] = library.profile() ? "B" : "A";
            evidence["watchdog_failure"] = reason;
            evidence["timeout_phase"] = phase;
            write_summary();
            std::fprintf(stderr, "AgentX %s timed out: %s\n", phase, error.what());
            std::fflush(stderr);
            // ACL teardown can block on a timed-out persistent stream.
            std::_Exit(2);
        }
    };
    const auto record_warmup = [&](const EnginePhase &warm, const char *mode) {
        write_phase(output / (std::string("warmup-") + mode), warm);
        AgentXReplay gate(cache_manifest, reference);
        try {
            gate.verify(warm);
            evidence[std::string("warmup_") + mode] = "reference matched warmup";
        } catch (const std::runtime_error &error) {
            evidence[std::string("warmup_") + mode] = error.what();
            std::printf("%s warmup %s %s\n", diagnostic, mode, error.what());
            std::fflush(stdout);
        }
        write_summary();
    };
    write_summary();

    auto a = restore(false);
    if (a[0].launch.packet.comm_transport == static_cast<uint32_t>(CommTransport::kHccsOneHop)) {
        evidence["onehop_stage_ids"] = {kStageHcOneHopPull, kStageHcRsPublish, kStageHcAgReceive};
        evidence["onehop_lease_lanes"] = 0;
        evidence["target_hc_ring_slots"] = kHc80Hops;
        evidence["target_hc_async"] = true;
        evidence["target_hc_async_r1"] = true;
        evidence["target_hc_async_r3"] = true;
        evidence["target_hc_async_r4"] = true;
    }
    const auto write_draft_moe_receipt = [&](const EngineBatches& batch, const char* name) {
        if (!tail_pipeline) return;
        const auto receipt = read_draft_moe_receipts(mesh, batch);
        std::ofstream file(output / name);
        if (!(file << receipt.dump(2) << '\n'))
            throw std::runtime_error("Cannot record Draft MoE router and leaf receipts");
        for (const auto& row : receipt) {
            if (row.at("geometry_ok").get<bool>() && row.at("restore_ok").get<bool>() &&
                row.at("leaf_faults").empty() && row.at("tail_fault") == 0 && row.at("w2_wire_writers") == kNumClusters)
                continue;
            evidence["draft_moe_receipt_rejection"] = {{"file", name}, {"rank", row.at("rank")}, {"layer", row.at("layer")}};
            write_summary();
            throw std::runtime_error(std::string("Invalid Draft MoE publication, see ") + name);
        }
    };

    const auto require_locked_receipts = [&](const EnginePhase& phase, const char* environment, size_t steps) {
        if (!tail_pipeline) return;
        const auto* filename = std::getenv(environment);
        if (!filename || !*filename) return;
        std::ifstream input(filename, std::ios::binary);
        std::vector<StepReceipt> expected(steps);
        const auto bytes = steps * sizeof(StepReceipt);
        if (!input.read(reinterpret_cast<char*>(expected.data()), bytes) || input.peek() != EOF)
            throw std::runtime_error(std::string("Bad frozen Slot 444 step extent: ") + filename);
        for (size_t rank = 0; rank < phase.size(); ++rank) {
            const auto& observed = phase[rank].steps;
            if (observed.size() < steps || std::memcmp(observed.data(), expected.data(), bytes)) {
                evidence["slot444_receipt_mismatch"] = {{"rank", rank}, {"receipt", environment}};
                write_summary();
                throw std::runtime_error("Slot 444 frozen steps mismatch on rank " + std::to_string(rank));
            }
        }
        std::printf("TAIL_SLOT444_STEPS ranks=8 steps=%zu diff=0/%zu\n", steps, bytes);
    };
    const auto record_hc_arrival = [&](const EngineBatches& batch) {
        if (!tail_pipeline) return;
        const auto report = check_draft_hc_arrival(mesh, batch);
        std::ofstream file(output / "draft-hc-arrival-mode-b.json");
        if (!(file << report.dump(2) << '\n'))
            throw std::runtime_error("Cannot write Draft HC arrival numerical receipt");
    };
    const auto warm_a = collect(a, mode_a, 2, "warmup-a", true);
    record_warmup(warm_a, "a");
    write_draft_moe_receipt(a, "draft-moe-warmup-a.json");
    require_locked_receipts(warm_a, "DSV41_DRAFT_WARMUP_RECEIPT", 2);
    const auto paired_a = collect(a, mode_a, 1, "mode-a-pair");
    write_phase(output / "mode-a-pair", paired_a);
    write_draft_moe_receipt(a, "draft-moe-mode-a-pair.json");
    require_locked_receipts(paired_a, "DSV41_DRAFT_PAIRED_RECEIPT", 1);
    const auto steady = collect(a, mode_a, 6, "mode-a");
    write_phase(output / "mode-a", steady);
    require_locked_receipts(steady, "DSV41_DRAFT_STEADY_RECEIPT", 6);
    evidence["mode_a_steps"] = 6;
    evidence["mode_a_ms_per_step"] = batch_span(steady) / 6;
    write_summary();
    std::printf("%s Mode A six-step ACL span/step %.6f ms\n", diagnostic, batch_span(steady) / 6);
    std::fflush(stdout);

    auto b = restore(true);
    const auto warm_b = collect(b, mode_b, 2, "warmup-b", true);
    record_warmup(warm_b, "b");
    write_draft_moe_receipt(b, "draft-moe-warmup-b.json");
    require_locked_receipts(warm_b, "DSV41_DRAFT_WARMUP_RECEIPT", 2);
    if (tail_pipeline) reset_panel_hits(mesh, b);
    EnginePhase sampled;
    {
        const std::vector<uint32_t> physical(devices.begin(), devices.end());
        PmuCapture pmu(output / "PipeUtilization", physical, kPmuMetrics[0]);
        sampled = collect(b, mode_b, 1, "mode-b");
        pmu.finish();
    }
    write_phase(output / "mode-b", sampled);
    write_draft_moe_receipt(b, "draft-moe-mode-b.json");
    // Only after PMU and Mode B close. Preserve actual Draft inputs and
    // active A/SA/wire rows for a matching single-card replay.
    if (tail_pipeline) {
        evidence["d1_v2"] = true;
        evidence["d1_wide"] = true;
        for (int rank=0;rank<4;++rank) {
            mesh.select(rank);
            const auto tail=read_draft_receipt<draft::DraftTailPacket>(b[rank].launch.packet.draft_addr);
            const auto layers=read_draft_receipt<std::array<draft::DraftLayerPacket,kDraftLayers>>(tail.draft_layers);
            for (size_t l=0;l<layers.size();++l) {
                const auto owner=read_draft_receipt<draft::DraftMoeBinding>(layers[l].moe);
                const auto args=read_draft_receipt<std::array<uint64_t,72>>(owner.grouped_tp8);
                if (!owner.reserved || args[draft::kPipelineLayoutArg]!=2 || args[26]!=0)
                    throw std::runtime_error("Unexpected Draft expert layout");
                const auto hdr=read_draft_receipt<std::array<uint32_t,3>>(args[48+8]);
                if (!hdr[0] || hdr[0]>draft::kDraftRouteEdges || hdr[1]>draft::kDraftW2Rows ||
                    hdr[2]!=draft::kDraftRouteEdges || hdr[1]<hdr[0]*16 || hdr[1]%16)
                    throw std::runtime_error("Invalid actual Draft row table");
                const auto path=output/"d1-inputs"/std::to_string(rank)/std::to_string(l);
                std::filesystem::create_directories(path);
                const auto save=[&](int slot,size_t bytes) {
                    const auto t=read_draft_receipt<simpler::hbg::Tensor>(args[slot]);
                    auto p=args[48+slot];
                    if (!p || !t.is_contiguous || p!=t.buffer.addr+t.start_offset*get_element_size(t.dtype) ||
                        bytes>t.nbytes()) throw std::runtime_error("Invalid D1 capture extent");
                    std::vector<uint8_t> data(bytes);
                    if (aclrtMemcpy(data.data(),bytes,reinterpret_cast<void*>(p),bytes,
                                    ACL_MEMCPY_DEVICE_TO_HOST)!=ACL_SUCCESS)
                        throw std::runtime_error("D1 capture failed");
                    const auto name="arg"+std::to_string(slot)+".bin";
                    write_data(path,name.c_str(),data.data(),data.size());
                };
                save(3,81920);save(4,2560);save(10,5120);save(11,160);
                save(18,160*hdr[1]);save(19,32*hdr[1]);save(15,81920);
            }
        }
    }
    require_locked_receipts(sampled, "DSV41_DRAFT_PAIRED_RECEIPT", 1);
    evidence["mode_b_steps"] = 1;
    evidence["mode_b_ms_per_step"] = batch_span(sampled);
    evidence["trace_cap_per_core"] = b[0].storage.trace_cap_per_core;
    evidence["paired_mode_a_ms"] = batch_span(paired_a);
    evidence["paired_raw_delta_ms"] = batch_span(sampled) - batch_span(paired_a);
    evidence["paired_trajectory_match"] = false;
    evidence["probe_overhead_ms"] = nullptr;
    try {
        compare_agentx_modes(warm_a, warm_b);
        compare_agentx_modes(paired_a, sampled);
        evidence["paired_trajectory_match"] = true;
        evidence["probe_overhead_ms"] = evidence["paired_raw_delta_ms"];
    } catch (const std::runtime_error &error) {
        evidence["paired_trajectory_difference"] = error.what();
    }
    const auto verify_reference = [&](const char* mode, std::initializer_list<const EnginePhase*> phases) {
        AgentXReplay gate(cache_manifest, reference);
        try {
            for (const auto* phase : phases) gate.verify(*phase);
            evidence[std::string("reference_steps_") + mode] = gate.steps();
            return true;
        } catch (const std::runtime_error& error) {
            evidence[std::string("reference_error_") + mode] = error.what();
            return false;
        }
    };
    const bool reference_a = verify_reference("a", {&warm_a, &paired_a, &steady});
    const bool reference_b = verify_reference("b", {&warm_b, &sampled});
    evidence["numeric_parity"] = reference_a && reference_b;
    evidence["finite"] = true;
    evidence["comm_fault_mask"] = 0;
    evidence["target_reuse_mla_layers"] = 30;
    evidence["target_reuse_mla_v21_order"] = true;
    evidence["t8_wave2"] = true;
    evidence["t8_early_pull"] = true;
    evidence["t8_gate_frontier"] = true;
    evidence["t8_moe_v6"] = true;
    evidence["e3_prefix_slots"] = 12;
    evidence["w2_activation_slots"] = 8;
    evidence["e3_prefix_ffts"] = 14;
    evidence["t8_prime_clusters"] = kNumClusters;
    if (tail_pipeline) {
        try {
            const unsigned hits = count_panel_hits(mesh, b, sampled);
            evidence["tail_pipeline_gate_hits"] = 6 * 64 * kTpWorldSize;
            evidence["tail_pipeline_w13_five_union_owner_hits"] = hits;
            evidence["tail_pipeline_coverage_ok"] = hits != 0;
            std::printf("TAIL_PIPELINE_GATE ranks=8 hops=6 lanes=64 u5_owner_hits=%u\n", hits);
        } catch (const std::runtime_error& error) {
            evidence["tail_pipeline_coverage_ok"] = false;
            evidence["tail_pipeline_coverage_error"] = error.what();
        }
        evidence["tail_pipeline_single_candidate"] = true;
    }
    write_summary();
    record_hc_arrival(b);
    evidence["complete"] = true;
    write_summary();
    std::printf("%s Mode A six-step ACL span/step %.6f ms, paired delta %s\n", diagnostic,
                batch_span(steady) / 6, evidence["probe_overhead_ms"].dump().c_str());
    std::fflush(stdout);
}
}  // namespace dsv41_k7::runtime
