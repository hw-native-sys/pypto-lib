#include "ipc_mesh.hpp"

#include <algorithm>
#include <chrono>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>

namespace dsv41_k7::runtime {
namespace {
void check(aclError status, const char* operation)
{
    if (status != ACL_SUCCESS)
        throw std::runtime_error(std::string(operation) + " failed with ACL status " + std::to_string(status));
}

aclrtPhysicalMemProp memory_on(int32_t device)
{
    aclrtPhysicalMemProp props{};
    props.handleType = ACL_MEM_HANDLE_TYPE_NONE;
    props.allocationType = ACL_MEM_ALLOCATION_TYPE_PINNED;
    props.memAttr = ACL_HBM_MEM_NORMAL;
    props.location.type = ACL_MEM_LOCATION_TYPE_DEVICE;
    props.location.id = device;
    return props;
}
}  // namespace

IpcMesh::IpcMesh(const Devices& devices, const Contexts& contexts, size_t bytes) : contexts_(contexts)
{
    if (bytes == 0 || std::set<int32_t>(devices.begin(), devices.end()).size() != devices.size() ||
        std::any_of(contexts_.begin(), contexts_.end(), [](auto context) { return !context; }))
        throw std::invalid_argument("IPC mesh requires eight distinct A5 devices, contexts, and a nonempty window");
    aclrtContext prior{};
    check(aclrtGetCurrentContext(&prior), "aclrtGetCurrentContext");
    try {
        std::array<uint64_t, kTpWorldSize> handles{};
        for (size_t rank = 0; rank < devices.size(); ++rank) {
            check(aclrtSetCurrentContext(contexts_[rank]), "aclrtSetCurrentContext");
            auto props = memory_on(devices[rank]);
            size_t granularity = 0;
            check(aclrtMemGetAllocationGranularity(&props, ACL_RT_MEM_ALLOC_GRANULARITY_MINIMUM, &granularity),
                  "aclrtMemGetAllocationGranularity");
            if (granularity == 0 || bytes > std::numeric_limits<size_t>::max() - (granularity - 1))
                throw std::runtime_error("Invalid HBM window granularity");
            const size_t aligned = ((bytes + granularity - 1) / granularity) * granularity;
            if (rank != 0 && bytes_ != aligned) throw std::runtime_error("Asymmetric HCCS window size");
            bytes_ = aligned;
            auto& local = views_[rank][rank];
            check(aclrtMallocPhysical(&local.handle, bytes_, &props, 0), "aclrtMallocPhysical");
            map(local);
            check(aclrtMemExportToShareableHandle(local.handle, ACL_MEM_HANDLE_TYPE_NONE, 0, &handles[rank]),
                  "aclrtMemExportToShareableHandle");
        }
        for (size_t rank = 0; rank < devices.size(); ++rank) {
            check(aclrtSetCurrentContext(contexts_[rank]), "aclrtSetCurrentContext");
            for (size_t peer = 0; peer < devices.size(); ++peer) {
                if (peer == rank) continue;
                int32_t reachable = 0;
                check(aclrtDeviceCanAccessPeer(&reachable, devices[rank], devices[peer]), "aclrtDeviceCanAccessPeer");
                if (!reachable) throw std::runtime_error("Requested HCCS peer is unreachable");
                const auto enabled = aclrtDeviceEnablePeerAccess(devices[peer], 0);
                if (enabled != ACL_SUCCESS) {
                    int32_t existing = 0;
                    check(aclrtDevicePeerAccessStatus(devices[rank], devices[peer], &existing),
                          "aclrtDevicePeerAccessStatus");
                    if (existing != 1) check(enabled, "aclrtDeviceEnablePeerAccess");
                }
                auto& view = views_[rank][peer];
                check(aclrtMemImportFromShareableHandle(handles[peer], devices[rank], &view.handle),
                      "aclrtMemImportFromShareableHandle");
                map(view);
            }
        }
        check(aclrtSetCurrentContext(prior), "aclrtSetCurrentContext");
    } catch (...) {
        release();
        aclrtSetCurrentContext(prior);
        throw;
    }
}

IpcMesh::~IpcMesh() { release(); }

void IpcMesh::map(Window& view)
{
    check(aclrtReserveMemAddress(&view.address, bytes_, 0, nullptr, 0), "aclrtReserveMemAddress");
    check(aclrtMapMem(view.address, bytes_, 0, view.handle, 0), "aclrtMapMem");
    view.mapped = true;
}

IpcMesh::Bases IpcMesh::bases(size_t rank) const
{
    Bases bases{};
    const auto& views = views_.at(rank);
    for (size_t i = 0; i < views.size(); ++i) bases[i] = reinterpret_cast<uint64_t>(views[i].address);
    return bases;
}

void IpcMesh::rank_barrier(const Streams& streams, int32_t timeout_ms) const
{
    if (timeout_ms <= 0) throw std::invalid_argument("HCCS rank barrier requires a positive timeout");
    aclrtContext prior{};
    check(aclrtGetCurrentContext(&prior), "aclrtGetCurrentContext");
    const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    try {
        for (size_t rank = 0; rank < streams.size(); ++rank) {
            if (!streams[rank]) throw std::invalid_argument("HCCS rank barrier requires each rank's stream");
            const auto left = std::chrono::ceil<std::chrono::milliseconds>(end - std::chrono::steady_clock::now());
            if (left.count() <= 0) throw std::runtime_error("HCCS rank barrier timed out");
            check(aclrtSetCurrentContext(contexts_[rank]), "aclrtSetCurrentContext");
            check(aclrtSynchronizeStreamWithTimeout(streams[rank], static_cast<int32_t>(left.count())),
                  "aclrtSynchronizeStreamWithTimeout");
        }
        check(aclrtSetCurrentContext(prior), "aclrtSetCurrentContext");
    } catch (...) {
        aclrtSetCurrentContext(prior);
        throw;
    }
}

void IpcMesh::release() noexcept
{
    aclrtContext prior{};
    aclrtGetCurrentContext(&prior);
    const auto close = [](Window& view) {
        if (view.mapped) aclrtUnmapMem(view.address);
        if (view.address) aclrtReleaseMemAddress(view.address);
        if (view.handle) aclrtFreePhysical(view.handle);
    };
    for (size_t rank = 0; rank < views_.size(); ++rank) {
        if (aclrtSetCurrentContext(contexts_[rank]) != ACL_SUCCESS) continue;
        for (size_t peer = 0; peer < views_.size(); ++peer) {
            if (peer != rank) close(views_[rank][peer]);
        }
    }
    for (size_t rank = 0; rank < views_.size(); ++rank) {
        if (aclrtSetCurrentContext(contexts_[rank]) == ACL_SUCCESS) close(views_[rank][rank]);
    }
    aclrtSetCurrentContext(prior);
}
}  // namespace dsv41_k7::runtime
