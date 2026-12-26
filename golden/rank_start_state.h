#pragma once

#include <cstdint>
#include <unordered_map>

namespace golden {

constexpr uint64_t kDeviceGateSlots = 2;

struct DeviceGateRun {
    uint64_t local_address;
    uint64_t epoch;
};

template <typename Runtime>
class DeviceGateRuns {
public:
    DeviceGateRuns(uint64_t local_base, uint64_t lane_bytes) : local_base_(local_base), lane_bytes_(lane_bytes) {}

    bool candidate(Runtime runtime, DeviceGateRun *run) const {
        if (run == nullptr || active_.find(runtime) != active_.end()) return false;
        const uint64_t epoch = next_epoch_ + 1;
        const uint64_t slot = (epoch - 1) % kDeviceGateSlots;
        const uint64_t local = local_base_ + slot * lane_bytes_;
        for (const auto &entry : active_)
            if (entry.second.local_address == local) return false;
        *run = {local, epoch};
        return true;
    }

    bool commit(Runtime runtime, DeviceGateRun run) {
        if (run.epoch != next_epoch_ + 1 || !active_.emplace(runtime, run).second) return false;
        next_epoch_ = run.epoch;
        return true;
    }

    bool find(Runtime runtime, DeviceGateRun *run) const {
        const auto active = active_.find(runtime);
        if (active == active_.end() || run == nullptr) return false;
        *run = active->second;
        return true;
    }

    bool retire(Runtime runtime) { return active_.erase(runtime) != 0; }

private:
    uint64_t local_base_;
    uint64_t lane_bytes_;
    uint64_t next_epoch_ = 0;
    std::unordered_map<Runtime, DeviceGateRun> active_;
};

}  // namespace golden
