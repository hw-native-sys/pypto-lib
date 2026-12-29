#include "stream_expert_weights.hpp"

#include <acl/acl.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>

namespace dsv41_k7::runtime {
namespace {
void check(aclError result, const char* operation)
{
    if (result != ACL_SUCCESS)
        throw std::runtime_error(std::string(operation) + " ACL status=" + std::to_string(result));
}

struct Chunk {
    const uint8_t* payload;
    const uint8_t* scales;
    uint8_t* packed_payload;
    uint8_t* packed_scales;
    size_t count;
    const ExpertBankFormat* payload_format;
    const ExpertBankFormat* scale_format;
    const InterleavedExpertBuffer* interleaved;
};

class PackWorkers {
public:
    PackWorkers()
    {
        try {
            for (unsigned i = 0; i < threads_.size(); ++i)
                threads_[i] = std::thread([this, i] { work(i); });
        } catch (...) {
            stop();
            throw;
        }
    }
    ~PackWorkers() { stop(); }
    PackWorkers(const PackWorkers&) = delete;
    PackWorkers& operator=(const PackWorkers&) = delete;

    void pack(const Chunk& chunk)
    {
        std::unique_lock<std::mutex> lock(mutex_);
        chunk_ = chunk;
        remaining_ = threads_.size();
        ++generation_;
        available_.notify_all();
        finished_.wait(lock, [this] { return remaining_ == 0; });
        if (failure_) std::rethrow_exception(failure_);
    }

private:
    void work(unsigned worker)
    {
        size_t generation = 0;
        while (true) {
            Chunk data{};
            {
                std::unique_lock<std::mutex> lock(mutex_);
                available_.wait(lock, [&] { return stop_ || generation != generation_; });
                if (stop_) return;
                generation = generation_;
                data = chunk_;
            }
            try {
                const auto begin = worker * data.count / threads_.size();
                const auto end = (worker + 1) * data.count / threads_.size();
                if (data.interleaved) {
                    for (size_t i = begin; i < end; ++i) {
                        data.interleaved->pack(data.payload + i * data.payload_format->packed_bytes,
                                               data.scales + i * data.scale_format->packed_bytes,
                                               data.packed_payload + i * data.interleaved->expert_bytes);
                    }
                } else {
                    for (size_t i = begin; i < end; ++i) {
                        data.payload_format->pack(data.payload + i * data.payload_format->packed_bytes,
                                                  data.packed_payload + i * data.payload_format->compact_bytes);
                        data.scale_format->pack(data.scales + i * data.scale_format->packed_bytes,
                                                data.packed_scales + i * data.scale_format->compact_bytes);
                    }
                }
            } catch (...) {
                std::lock_guard<std::mutex> lock(mutex_);
                if (!failure_) failure_ = std::current_exception();
            }
            {
                std::lock_guard<std::mutex> lock(mutex_);
                if (--remaining_ == 0) finished_.notify_one();
            }
        }
    }

    void stop() noexcept
    {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_ = true;
        }
        available_.notify_all();
        for (auto& thread : threads_)
            if (thread.joinable()) thread.join();
    }

    std::array<std::thread, kExpertLoaderThreads> threads_;
    std::mutex mutex_;
    std::condition_variable available_, finished_;
    Chunk chunk_{};
    std::exception_ptr failure_;
    size_t generation_{}, remaining_{};
    bool stop_{};
};

class TransferSlot {
public:
    TransferSlot(size_t payload, size_t scales) : payload_capacity_(payload)
    {
        check(aclrtCreateStream(&stream_), "Expert weight aclrtCreateStream");
        const auto status = aclrtMallocHost(&pinned_, payload + scales);
        if (status != ACL_SUCCESS) {
            aclrtDestroyStream(stream_);
            check(status, "Expert weight aclrtMallocHost");
        }
    }

    ~TransferSlot()
    {
        if (busy_) aclrtSynchronizeStream(stream_);
        aclrtDestroyStream(stream_);
        aclrtFreeHost(pinned_);
    }
    TransferSlot(const TransferSlot&) = delete;
    TransferSlot& operator=(const TransferSlot&) = delete;

    uint8_t* payload() { return static_cast<uint8_t*>(pinned_); }
    uint8_t* scales() { return payload() + payload_capacity_; }

    void retire()
    {
        if (!busy_) return;
        check(aclrtSynchronizeStream(stream_), "Expert weight async H2D retirement");
        busy_ = false;
    }

    void submit(const ExpertWeightBuffers& dst, size_t offset, size_t count, size_t payload_bytes, size_t scale_bytes)
    {
        auto* dst_w = static_cast<uint8_t*>(dst.payload) + offset * payload_bytes;
        const auto w = count * payload_bytes;
        const auto s = count * scale_bytes;
        busy_ = true;
        check(aclrtMemcpyAsync(dst_w, w, payload(), w, ACL_MEMCPY_HOST_TO_DEVICE, stream_), "Expert weight payload H2D");
        if (s) {
            auto* dst_s = static_cast<uint8_t*>(dst.scales) + offset * scale_bytes;
            check(aclrtMemcpyAsync(dst_s, s, scales(), s, ACL_MEMCPY_HOST_TO_DEVICE, stream_), "Expert weight E8M0 scale H2D");
        }
    }

private:
    size_t payload_capacity_;
    aclrtStream stream_{};
    void* pinned_{};
    bool busy_{};
};

ExpertWeightLoadStats stream(const Weights& weights, uint32_t rank, size_t first, size_t experts,
                             const ExpertBankFormat& payload_format, const ExpertBankFormat& scale_format,
                             const ExpertWeightBuffers& destination, const InterleavedExpertBuffer* interleaved)
{
    constexpr size_t max_experts = kTargetLayers * kTargetExperts;
    if (!experts || first >= max_experts || experts > max_experts - first)
        throw std::invalid_argument("Invalid expert weight range");
    const size_t payload_per_expert = interleaved ? interleaved->expert_bytes : payload_format.compact_bytes;
    const size_t scales_per_expert = interleaved ? 0 : scale_format.compact_bytes;
    const auto payload_bytes = experts * payload_per_expert;
    const auto scale_bytes = experts * scales_per_expert;
    if (!destination.payload || destination.payload_bytes < payload_bytes || !payload_per_expert ||
        (interleaved && !interleaved->pack))
        throw std::invalid_argument("Expert weight device bank is smaller than its packed range");
    if (!interleaved) {
        if (!destination.scales || destination.scale_bytes < scale_bytes || !scales_per_expert)
            throw std::invalid_argument("Expert scale bank is smaller than its packed range");
        const auto payload_start = reinterpret_cast<uintptr_t>(destination.payload);
        const auto scale_start = reinterpret_cast<uintptr_t>(destination.scales);
        if (payload_start < scale_start ? scale_start - payload_start < payload_bytes
                                        : payload_start - scale_start < scale_bytes)
            throw std::invalid_argument("Expert weight payload and scales must occupy distinct device ranges");
    }

    const auto start = std::chrono::steady_clock::now();
    const auto payload = weights.rank_view(payload_format.name, rank, first * payload_format.packed_bytes,
                                           experts * payload_format.packed_bytes);
    const auto scales = weights.rank_view(scale_format.name, rank, first * scale_format.packed_bytes,
                                          experts * scale_format.packed_bytes);
    const auto* src_w = reinterpret_cast<const uint8_t*>(payload.data());
    const auto* src_s = reinterpret_cast<const uint8_t*>(scales.data());
    constexpr size_t slot_budget = 48 * 1024 * 1024;
    const size_t chunk = slot_budget / (payload_per_expert + scales_per_expert);
    if (!chunk) throw std::invalid_argument("Expert is larger than the staging slot");
    const size_t slot_experts = std::min(chunk, experts);
    std::array<TransferSlot, 2> slots{{{slot_experts * payload_per_expert, slot_experts * scales_per_expert},
                                       {slot_experts * payload_per_expert, slot_experts * scales_per_expert}}};
    PackWorkers pool;
    for (size_t offset = 0; offset < experts; offset += slot_experts) {
        auto& slot = slots[(offset / slot_experts) % slots.size()];
        slot.retire();
        const auto count = std::min(slot_experts, experts - offset);
        pool.pack({src_w + offset * payload_format.packed_bytes, src_s + offset * scale_format.packed_bytes,
                   slot.payload(), slot.scales(), count, &payload_format, &scale_format, interleaved});
        slot.submit(destination, offset, count, payload_per_expert, scales_per_expert);
    }
    for (auto& slot : slots) slot.retire();
    const auto seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    return {experts, payload.size() + scales.size(), payload_bytes + scale_bytes, seconds};
}
}  // namespace

ExpertWeightLoadStats stream_expert_weights(const Weights& weights, uint32_t rank,
                                           size_t first, size_t experts,
                                           const ExpertBankFormat& payload, const ExpertBankFormat& scales,
                                           const ExpertWeightBuffers& destination)
{
    return stream(weights, rank, first, experts, payload, scales, destination, nullptr);
}

ExpertWeightLoadStats stream_interleaved_expert_weights(const Weights& weights, uint32_t rank,
                                                       size_t first, size_t experts,
                                                       const ExpertBankFormat& payload, const ExpertBankFormat& scales,
                                                       const InterleavedExpertBuffer& destination)
{
    return stream(weights, rank, first, experts, payload, scales,
                  {destination.data, destination.bytes, nullptr, 0}, &destination);
}
}  // namespace dsv41_k7::runtime
