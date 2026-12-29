#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <acl/acl.h>
#include <dsv41_k7/config.hpp>

namespace dsv41_k7::runtime {

// Requires aclInit. Each context belongs to the calling application. Keep
// the mesh alive until all engines using its device views have retired.
class IpcMesh {
public:
    using Devices = std::array<int32_t, kTpWorldSize>;
    using Contexts = std::array<aclrtContext, kTpWorldSize>;
    using Streams = std::array<aclrtStream, kTpWorldSize>;
    using Bases = std::array<uint64_t, kTpWorldSize>;

    IpcMesh(const Devices& devices, const Contexts& contexts, size_t bytes);
    ~IpcMesh();
    IpcMesh(const IpcMesh&) = delete;
    IpcMesh& operator=(const IpcMesh&) = delete;

    Bases bases(size_t rank) const;
    size_t bytes() const { return bytes_; }
    void rank_barrier(const Streams& streams, int32_t timeout_ms) const;

private:
    struct Window {
        aclrtDrvMemHandle handle{};
        void* address{};
        bool mapped{};
    };
    using Windows = std::array<Window, kTpWorldSize>;
    void map(Window& view);
    void release() noexcept;

    Contexts contexts_;
    std::array<Windows, kTpWorldSize> views_{};
    size_t bytes_{};
};
}  // namespace dsv41_k7::runtime
