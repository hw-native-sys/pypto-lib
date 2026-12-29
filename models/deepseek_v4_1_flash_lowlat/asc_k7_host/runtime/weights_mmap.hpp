#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

#include <dsv41_k7/config.hpp>

namespace dsv41_k7::runtime {

class WeightView {
public:
    WeightView(const std::filesystem::path& path, uint64_t file_bytes, uint64_t offset, size_t bytes,
               bool normalize_shared_w2_padding = false);
    ~WeightView();
    WeightView(const WeightView&) = delete;
    WeightView& operator=(const WeightView&) = delete;

    const std::byte* data() const { return static_cast<const std::byte*>(mapping_) + lead_; }
    size_t size() const { return size_; }

private:
    void* mapping_;
    size_t lead_;
    size_t size_;
};

struct WeightTensor {
    std::filesystem::path path;
    std::vector<uint64_t> shape;
    std::string dtype;
    uint64_t bytes;
};

class Weights {
public:
    Weights(std::filesystem::path tensors = {}, std::filesystem::path engram = {});

    const WeightTensor& tensor(const std::string& name) const { return tensors_.at(name); }
    size_t tensor_count() const { return tensors_.size(); }
    size_t filepin_tensor_count() const { return filepin_tensor_count_; }
    bool disk_weights() const { return disk_weights_; }
    bool routed_nz() const { return routed_nz_; }
    bool accepts_tensor_carrier(const std::string& name) const;
    bool accepts_engram_carrier(uint32_t rank) const;
    std::filesystem::path engram_path(uint32_t rank) const;
    WeightView rank_view(const std::string& name, uint32_t rank, uint64_t offset, size_t bytes) const;
    WeightView engram_view(uint32_t rank, uint64_t offset, size_t bytes) const;

private:
    std::map<std::string, WeightTensor> tensors_;
    std::filesystem::path engram_;
    size_t filepin_tensor_count_{};
    bool disk_weights_{};
    bool routed_nz_{};
    bool allow_disk_{};
    bool engram_is_tmpfs_{};
};
}  // namespace dsv41_k7::runtime
