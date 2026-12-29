#include <acl/acl.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>

#include <dsv41_k7/engram_if.hpp>
#include "platform_comm/comm_context.h"
#include "engram_window.hpp"

namespace {
using namespace dsv41_k7;
using namespace dsv41_k7::engram;

static_assert(sizeof(off_t) >= 8, "64-bit off_t required for Engram slab pread");
static_assert(kSlabBytes <= static_cast<uint64_t>(std::numeric_limits<off_t>::max()));

class SlabFile {
public:
    explicit SlabFile(const char *path)
    {
        const int fd = open(path, O_RDONLY | O_CLOEXEC);
        if (fd == -1) return;
        struct stat info {};
        if (fstat(fd, &info) == 0 && S_ISREG(info.st_mode) && static_cast<uint64_t>(info.st_size) == kSlabBytes) {
            fd_ = fd;
            (void)posix_fadvise(fd_, 0, static_cast<off_t>(kSlabBytes), POSIX_FADV_SEQUENTIAL);
            return;
        }
        close(fd);
    }
    ~SlabFile()
    {
        if (fd_ != -1) {
            (void)posix_fadvise(fd_, 0, static_cast<off_t>(kSlabBytes), POSIX_FADV_DONTNEED);
            close(fd_);
        }
    }
    SlabFile(const SlabFile &) = delete;
    SlabFile &operator=(const SlabFile &) = delete;

    bool valid() const { return fd_ != -1; }
    int fd() const { return fd_; }

    bool read_exact(void *dst, size_t bytes, uint64_t offset) const
    {
        auto *out = static_cast<uint8_t *>(dst);
        size_t done = 0;
        while (done < bytes) {
            const ssize_t got = pread(fd_, out + done, bytes - done, static_cast<off_t>(offset + done));
            if (got < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (got == 0) return false;
            done += static_cast<size_t>(got);
        }
        return true;
    }

private:
    int fd_ = -1;
};

class HostBounceBuffer {
public:
    HostBounceBuffer() = default;
    ~HostBounceBuffer()
    {
        if (!ptr_) return;
        if (pinned_) (void)aclrtFreeHost(ptr_);
        else std::free(ptr_);
    }
    HostBounceBuffer(const HostBounceBuffer &) = delete;
    HostBounceBuffer &operator=(const HostBounceBuffer &) = delete;

    bool alloc_pinned(size_t bytes)
    {
        if (ptr_) return pinned_;
        void *mem = nullptr;
        if (aclrtMallocHost(&mem, bytes) != ACL_SUCCESS || !mem) return false;
        ptr_ = mem;
        pinned_ = true;
        return true;
    }

    bool alloc_pageable(size_t bytes)
    {
        if (ptr_) return true;
        ptr_ = std::malloc(bytes);
        pinned_ = false;
        return ptr_ != nullptr;
    }

    void *data() const { return ptr_; }

private:
    void *ptr_{};
    bool pinned_{false};
};
}  // namespace

extern "C" int dsv41_upload_engram_ipc(const char *slab_path, uint32_t rank, const uint64_t *peer_windows,
                                     uint64_t window_bytes, uint64_t offset, uint64_t device_bases)
{
    if (rank >= kTpWorldSize || !peer_windows || offset % 64 || !device_bases)
        return -1;
    if (offset > window_bytes || kSlabBytes > window_bytes - offset)
        return -2;
    ShardBases bases{};
    for (int owner = 0; owner < kTpWorldSize; ++owner) {
        const auto base = peer_windows[owner];
        if (!base || base % 64 || base > UINT64_MAX - offset - kSlabBytes) return -3;
        for (int peer = 0; peer < owner; ++peer) {
            if (base + offset == bases.base[peer]) return -3;
        }
        bases.base[owner] = base + offset;
    }

    constexpr size_t ChunkBytes = 64 * 1024 * 1024;
    HostBounceBuffer buffer;
    if (!buffer.alloc_pinned(ChunkBytes) && !buffer.alloc_pageable(ChunkBytes)) {
        return -5;
    }

    auto *target = reinterpret_cast<uint8_t *>(bases.base[rank]);
    void *host_buf = buffer.data();

    const char *st_dir = std::getenv("DSV41_ENGRAM_SAFETENSORS_DIR");
    if (st_dir && *st_dir) {
        // Fast RAM-tmpfs direct upload from pinned 1017 safetensors shards 47 & 48.
        // Layout is byte-identical to engram-rank<r>.raw (verified against pack_engram_16 & SHA-256).
        const std::string p0 = std::string(st_dir) + "/model-00047-of-00048.safetensors";
        const std::string p1 = std::string(st_dir) + "/model-00048-of-00048.safetensors";
        constexpr uint64_t kExpectedSize[2] = {101535150936ULL, 101537926640ULL};
        constexpr uint64_t kWeightOff[2] = {664ULL, 672ULL};
        constexpr uint64_t kScaleOff[2] = {98305579672ULL, 98308271264ULL};
        int fds[2] = {open(p0.c_str(), O_RDONLY | O_CLOEXEC), open(p1.c_str(), O_RDONLY | O_CLOEXEC)};
        bool ok = (fds[0] >= 0 && fds[1] >= 0);
        for (int b = 0; b < 2 && ok; ++b) {
            struct stat st {};
            uint64_t hdr_len = 0;
            if (fstat(fds[b], &st) != 0 || static_cast<uint64_t>(st.st_size) != kExpectedSize[b] ||
                pread(fds[b], &hdr_len, sizeof(hdr_len), 0) != static_cast<ssize_t>(sizeof(hdr_len)) ||
                hdr_len + 8ULL != kWeightOff[b]) {
                ok = false;
            }
        }
        if (ok) {
            auto rc = aclrtMemset(target, kSlabBytes, 0, kSlabBytes);
            if (rc != ACL_SUCCESS) {
                close(fds[0]); close(fds[1]);
                return rc;
            }
            auto stream_slice = [&](int fd, uint64_t src_off, uint64_t dst_off, uint64_t total_len) -> int {
                for (uint64_t done = 0; done < total_len; done += ChunkBytes) {
                    const size_t want = static_cast<size_t>(
                        total_len - done < ChunkBytes ? total_len - done : ChunkBytes);
                    size_t got = 0;
                    while (got < want) {
                        const ssize_t r = pread(fd, static_cast<uint8_t *>(host_buf) + got, want - got,
                                                static_cast<off_t>(src_off + done + got));
                        if (r < 0) { if (errno == EINTR) continue; return -4; }
                        if (r == 0) return -4;
                        got += static_cast<size_t>(r);
                    }
                    const auto c_rc = aclrtMemcpy(target + dst_off + done, want, host_buf, want,
                                                  ACL_MEMCPY_HOST_TO_DEVICE);
                    if (c_rc != ACL_SUCCESS) return c_rc;
                }
                return 0;
            };
            int err = 0;
            for (int b = 0; b < 2 && err == 0; ++b) {
                const uint64_t gstart = uint64_t{rank} * uint64_t{kShardRows};
                const uint64_t brow = static_cast<uint64_t>(kBankRows[b]);
                const uint64_t valid = gstart < brow ? (brow - gstart < uint64_t{kShardRows} ? brow - gstart : uint64_t{kShardRows}) : 0ULL;
                if (valid == 0) continue;
                const uint64_t slab_row = uint64_t{static_cast<uint32_t>(b)} * uint64_t{kShardRows};
                err = stream_slice(fds[b], kScaleOff[b] + gstart * kScaleBytes,
                                   slab_row * kScaleBytes, valid * kScaleBytes);
                if (err == 0) {
                    err = stream_slice(fds[b], kWeightOff[b] + gstart * kFeatureWidth,
                                       kPayloadStart + slab_row * kFeatureWidth, valid * kFeatureWidth);
                }
            }
            close(fds[0]);
            close(fds[1]);
            if (err != 0) return err;
            return aclrtMemcpy(reinterpret_cast<void *>(device_bases), sizeof(bases), &bases,
                               sizeof(bases), ACL_MEMCPY_HOST_TO_DEVICE);
        }
        if (fds[0] >= 0) close(fds[0]);
        if (fds[1] >= 0) close(fds[1]);
    }

    if (!slab_path) return -4;
    SlabFile slab(slab_path);
    if (!slab.valid()) return -4;

    for (uint64_t at = 0; at < kSlabBytes; at += ChunkBytes) {
        const size_t want = static_cast<size_t>(kSlabBytes - at < ChunkBytes ? kSlabBytes - at : ChunkBytes);
        if (!slab.read_exact(host_buf, want, at)) return -4;
        (void)posix_fadvise(slab.fd(), static_cast<off_t>(at), static_cast<off_t>(want), POSIX_FADV_DONTNEED);
        const auto copy_rc = aclrtMemcpy(target + at, want, host_buf, want, ACL_MEMCPY_HOST_TO_DEVICE);
        if (copy_rc != ACL_SUCCESS) return copy_rc;
    }

    return aclrtMemcpy(reinterpret_cast<void *>(device_bases), sizeof(bases), &bases,
                       sizeof(bases), ACL_MEMCPY_HOST_TO_DEVICE);
}

extern "C" int dsv41_upload_engram_window(const char *slab_path, uint32_t rank, uint64_t local_window_base,
                                        uint64_t offset, uint64_t context, uint64_t device_bases)
{
    // The installed communication ABI publishes the peer window bases in
    // logical rank order, including this rank's own device-local address.
    constexpr size_t PrefixBytes = offsetof(CommContext, windowsIn) + kTpWorldSize * sizeof(uint64_t);
    static_assert(PrefixBytes == 80);
    if (rank >= kTpWorldSize || !local_window_base || !context) return -1;
    CommContext windows{};
    const auto rc = aclrtMemcpy(&windows, sizeof(windows), reinterpret_cast<const void *>(context),
                                PrefixBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    if (rc != ACL_SUCCESS) return rc;
    if (windows.rankId != rank || windows.rankNum != kTpWorldSize || windows.windowsIn[rank] != local_window_base)
        return -2;
    return dsv41_upload_engram_ipc(slab_path, rank, windows.windowsIn, windows.winSize, offset, device_bases);
}
