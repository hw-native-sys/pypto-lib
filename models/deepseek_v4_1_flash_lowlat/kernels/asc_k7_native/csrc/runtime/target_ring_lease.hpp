#pragma once

__aicore__ inline bool failed(__gm__ TargetOneHopWindow& local, uint32_t epoch)
{
    return static_cast<uint32_t>(__builtin_cce_ld_dev(&local.failure.epoch, 0)) == epoch;
}

__aicore__ __attribute__((noinline)) bool onehop_wait(__gm__ comm::WireTag& tag,
                                                      __gm__ TargetOneHopWindow& local,
                                                      uint32_t wanted, uint32_t epoch)
{
    for (uint32_t i = 0; i < GlobalRingContract::wait_attempts; ++i) {
        const auto seen = static_cast<uint32_t>(__builtin_cce_ld_dev(&tag.epoch, 0));
        if (seen == wanted) return true;
        if (seen > wanted || (!(i & 127u) && failed(local, epoch))) break;
    }
    return false;
}

__aicore__ inline __gm__ TargetOneHopWindow& local_window(const __gm__ TargetOneHop& packet)
{
    return *addr<TargetOneHopWindow>(packet.peers[packet.rank]);
}
