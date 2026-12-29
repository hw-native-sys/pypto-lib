#pragma once

#include <acl/acl_prof.h>
#include <array>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace dsv41_k7::runtime {

struct PmuMetric {
    const char *name;
    aclprofAicoreMetrics metric;
};

inline constexpr std::array<PmuMetric, 5> kPmuMetrics{{
    {"PipeUtilization", ACL_AICORE_PIPE_UTILIZATION},
    {"MemoryUB", ACL_AICORE_MEMORY_UB},
    {"MemoryL0", ACL_AICORE_L0B_AND_WIDTH},
    {"ResourceConflictRatio", ACL_AICORE_RESOURCE_CONFLICT_RATIO},
    {"Memory", ACL_AICORE_MEMORY_BANDWIDTH},
}};

class PmuCapture {
public:
    PmuCapture(const std::filesystem::path &dir, std::vector<uint32_t> devices, PmuMetric metric) {
        if (devices.empty() || !std::filesystem::create_directory(dir))
            throw std::runtime_error("PMU capture requires devices and a new output directory");
        const auto path = dir.string();
        check(aclprofInit(path.c_str(), path.size()), "aclprofInit");
        initialized_ = true;
        try {
            config_ = aclprofCreateConfig(devices.data(), static_cast<uint32_t>(devices.size()), metric.metric, nullptr,
                                          ACL_PROF_TASK_TIME | ACL_PROF_AICORE_METRICS);
            if (!config_) throw std::runtime_error("aclprofCreateConfig failed");
            check(aclprofStart(config_), "aclprofStart");
            active_ = true;
        } catch (...) {
            cleanup();
            throw;
        }
    }

    PmuCapture(const PmuCapture &) = delete;
    PmuCapture &operator=(const PmuCapture &) = delete;

    ~PmuCapture() { cleanup(); }

    // The caller synchronizes its instrumented launch before this call.
    void finish() {
        check(aclprofStop(config_), "aclprofStop");
        active_ = false;
        check(aclprofDestroyConfig(config_), "aclprofDestroyConfig");
        config_ = nullptr;
        check(aclprofFinalize(), "aclprofFinalize");
        initialized_ = false;
    }

private:
    static void check(aclError code, const char *operation) {
        if (code != ACL_SUCCESS)
            throw std::runtime_error(std::string(operation) + " failed with " + std::to_string(code));
    }

    void cleanup() noexcept {
        if (active_) aclprofStop(config_);
        if (config_) aclprofDestroyConfig(config_);
        if (initialized_) aclprofFinalize();
    }

    aclprofConfig *config_ = nullptr;
    bool active_ = false;
    bool initialized_ = false;
};

}  // namespace dsv41_k7::runtime
