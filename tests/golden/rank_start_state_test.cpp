#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>

#include "golden/rank_start_state.h"

int main() {
    golden::DeviceGateRuns<int> runs(0x1000, 0x200);
    golden::DeviceGateRun first{};
    golden::DeviceGateRun second{};
    assert(runs.candidate(1, &first));
    assert(runs.commit(1, first));
    assert(runs.candidate(2, &second));
    assert(runs.commit(2, second));
    assert(first.local_address != second.local_address);
    assert(first.epoch == 1 && second.epoch == 2);

    std::array<std::array<uint64_t, 2>, 2> results{};
    results[0] = {first.epoch, first.epoch};
    results[1] = {second.epoch, second.epoch};

    golden::DeviceGateRun retiring{};
    assert(runs.find(1, &retiring));
    const std::size_t first_slot = (retiring.local_address - 0x1000) / 0x200;
    assert(results[first_slot][0] == retiring.epoch);
    assert(results[first_slot][1] == retiring.epoch);
    assert(runs.retire(1));

    golden::DeviceGateRun third{};
    assert(runs.candidate(3, &third));
    assert(third.local_address == first.local_address);
    assert(third.epoch == 3);
    assert(runs.commit(3, third));
    assert(!runs.candidate(4, &retiring));
}
