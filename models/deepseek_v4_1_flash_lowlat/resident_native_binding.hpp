// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.


// Included at the end of resident_native_host.cpp so the binding can use the
// private HostCycle and HostDecodeSample types without exporting them.
#include "resident_native_abi.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/unique_ptr.h>
#include <nanobind/stl/vector.h>

namespace {
namespace nb = nanobind;
using resident::host::Engram;

static_assert(alignof(HostDecodeSample) == 8 && offsetof(HostDecodeSample, device) == 0);
static_assert(offsetof(HostDecodeSample, host_begin_ns) == 128);
static_assert(offsetof(HostDecodeSample, host_end_ns) == 136);
static_assert(offsetof(HostDecodeSample, gather_ns) == 144);
static_assert(offsetof(HostDecodeSample, upload_and_align_ns) == 152);
static_assert(offsetof(HostDecodeSample, launch_to_readback_ns) == 160);

using EngramSpan = std::tuple<nb::bytes, uint64_t, uint64_t, uint64_t>;

void check_acl(int status, const char *operation)
{
    if (status) throw std::runtime_error(std::string(operation) + " failed with ACL code " + std::to_string(status));
}

class PreparedDecode {
public:
    PreparedDecode(std::shared_ptr<Engram> engram, int device, int rank, uintptr_t packet, uintptr_t stream,
                   uintptr_t staging, uintptr_t receipt, uintptr_t upload_flag)
        : engram_(std::move(engram)), device_(device), rank_(rank),
          packet_(reinterpret_cast<const resident::SegmentPacket *>(packet)), stream_(reinterpret_cast<aclrtStream>(stream)),
          staging_(reinterpret_cast<void *>(staging)), receipt_(reinterpret_cast<const void *>(receipt)),
          upload_flag_(reinterpret_cast<void *>(upload_flag))
    {
        if (!engram_ || device < 0 || rank < 0 || rank >= 8 || !stream || !packet || (packet & 63) ||
            !staging || !receipt || !upload_flag)
            throw std::invalid_argument("Invalid direct-resident decode resources");
        cycle_.reset(static_cast<HostCycle *>(open_host_cycle()));
        if (!cycle_) throw std::runtime_error("Could not allocate the pinned native cycle arena");
        check_acl(prepare_native_dispatch(cycle_.get(), engram_.get(), stream_, rank_), "Prepare persistent decode");
    }

    int stage(const std::vector<int32_t> &tokens, const std::vector<int32_t> &prior)
    {
        nb::gil_scoped_release release;
        return stage_native_engram(cycle_.get(), engram_.get(), tokens.data(), tokens.size(),
                                   prior.data(), prior.size(), staging_);
    }

    auto run(int32_t position, int32_t anchor, int32_t eos, const std::vector<int32_t> &prior,
             int budget, const std::optional<nb::bytes> &stage_path)
    {
        if (position < 0 || budget < 0 || budget > std::numeric_limits<int32_t>::max() - position ||
            prior.size() != static_cast<size_t>(std::min(position, resident::host::History)))
            throw std::invalid_argument("Invalid native decode bounds or history");
        std::vector<int32_t> tokens(budget);
        std::vector<HostDecodeSample> samples(budget);
        int emitted = 0, cycles = 0, status;
        const char *path = stage_path ? stage_path->c_str() : nullptr;
        {
            nb::gil_scoped_release release;
            auto decode = stage_path ? run_native_decode_persistent : run_native_decode_staged;
            status = decode(cycle_.get(), engram_.get(), device_, packet_, stream_, staging_, receipt_,
                            position, anchor, eos, prior.data(), budget, tokens.data(), &emitted, samples.data(),
                            &cycles, path, rank_, upload_flag_);
        }
        tokens.resize(emitted);
        return std::make_tuple(status, std::move(tokens),
                               nb::bytes(cycles ? samples.data() : nullptr, cycles * sizeof(HostDecodeSample)));
    }

private:
    std::shared_ptr<Engram> engram_;
    int device_;
    int rank_;
    const resident::SegmentPacket *packet_;
    aclrtStream stream_;
    void *staging_;
    const void *receipt_;
    void *upload_flag_;
    // Destroy first, while the stream and Engram are still live.
    std::unique_ptr<HostCycle> cycle_;
};

nb::bytes tensor_descriptor(uint64_t address, const std::vector<uint32_t> &shape, uint8_t dtype)
{
    auto type = static_cast<DataType>(dtype);
    auto itemsize = get_element_size(type);
    if (!address || shape.empty() || shape.size() > MAX_TENSOR_DIMS || !itemsize || address % itemsize)
        throw std::invalid_argument("Invalid direct-resident Tensor address, rank or dtype");
    uint32_t elements = 1;
    for (auto axis : shape) {
        if (axis == 0 || elements > UINT32_MAX / axis)
            throw std::invalid_argument("Invalid direct-resident Tensor extent");
        elements *= axis;
    }
    Tensor descriptor{};
    // Initialize in place so the unused shape and stride entries remain zero.
    descriptor.init_external(reinterpret_cast<void *>(address), elements * itemsize, shape.data(),
                             shape.size(), type, 0);
    return nb::bytes(&descriptor, sizeof(descriptor));
}
} // namespace

NB_MODULE(PYPTO_DIRECT_MODULE, module)
{
    module.attr("abi_digest") = PYPTO_DIRECT_ABI;
    module.def("align_and_launch", [](int device, uintptr_t packet, uintptr_t stream) {
        return align_and_launch(device, reinterpret_cast<const resident::SegmentPacket *>(packet),
                                reinterpret_cast<void *>(stream));
    }, nb::call_guard<nb::gil_scoped_release>());
    module.def("tensor_descriptor", &tensor_descriptor);
    module.def("native_mesh_partials", &native_mesh_partials);
    module.def("native_target_packet_version", &native_target_packet_version);
    module.def("native_moe_replication", &native_moe_replication);
    module.def("create_stream", []() {
        aclrtStream stream = nullptr;
        int status = aclrtCreateStream(&stream);
        return std::make_tuple(status, reinterpret_cast<uintptr_t>(stream));
    }, nb::call_guard<nb::gil_scoped_release>());
    module.def("destroy_stream", [](uintptr_t stream) {
        return aclrtDestroyStream(reinterpret_cast<aclrtStream>(stream));
    }, nb::call_guard<nb::gil_scoped_release>());
    module.def("synchronize_stream", [](uintptr_t stream, int32_t timeout) {
        return aclrtSynchronizeStreamWithTimeout(reinterpret_cast<aclrtStream>(stream), timeout);
    }, nb::call_guard<nb::gil_scoped_release>());
    module.def("make_hc_notice", []() {
        aclrtCntNotify notice = nullptr;
        uint64_t address = 0;
        uint32_t id = 0;
        int status = make_hc_notice(&notice, &address, &id);
        return std::make_tuple(status, reinterpret_cast<uintptr_t>(notice), address, id);
    }, nb::call_guard<nb::gil_scoped_release>());
    module.def("reset_hc_notice", [](uintptr_t notice, uintptr_t stream) {
        return reset_hc_notice(reinterpret_cast<aclrtCntNotify>(notice), reinterpret_cast<aclrtStream>(stream));
    }, nb::call_guard<nb::gil_scoped_release>());
    module.def("free_hc_notice", [](uintptr_t notice, uint32_t id) {
        return free_hc_notice(reinterpret_cast<aclrtCntNotify>(notice), id);
    }, nb::call_guard<nb::gil_scoped_release>());

    nb::class_<Engram>(module, "Engram");
    module.def("open_engram", [](const std::vector<EngramSpan> &spans, uintptr_t vocabulary, uintptr_t multipliers,
                                uintptr_t buckets, int64_t pad) {
        if (spans.size() != resident::host::Banks || !vocabulary || !multipliers || !buckets)
            throw std::invalid_argument("Invalid native Engram table metadata");
        resident::host::TableSpan tables[resident::host::Banks]{};
        for (size_t idx = 0; idx < spans.size(); ++idx) {
            const auto &[path, weight, scales, rows] = spans[idx];
            tables[idx] = {path.c_str(), weight, scales, rows};
        }
        nb::gil_scoped_release release;
        return std::shared_ptr<Engram>(static_cast<Engram *>(open_host_engram(
            tables, reinterpret_cast<const int64_t *>(vocabulary), reinterpret_cast<const int64_t *>(multipliers),
            reinterpret_cast<const int64_t *>(buckets), pad)));
    });
    module.def("gather_engram", [](const Engram &engram, const std::vector<int32_t> &tokens,
                                 const std::vector<int32_t> &prior, uintptr_t output, uintptr_t hashes) {
        return gather_host_engram(&engram, tokens.data(), tokens.size(), prior.data(), prior.size(),
                                  reinterpret_cast<uint8_t *>(output), reinterpret_cast<uint64_t *>(hashes));
    }, nb::call_guard<nb::gil_scoped_release>());

    nb::class_<PreparedDecode>(module, "PreparedDecode")
        .def("stage", &PreparedDecode::stage)
        .def("run", &PreparedDecode::run);
    module.def("prepare_decode", [](std::shared_ptr<Engram> engram, int device, int rank, uintptr_t packet,
                                   uintptr_t stream, uintptr_t staging, uintptr_t receipt, uintptr_t upload_flag) {
        return std::make_unique<PreparedDecode>(std::move(engram), device, rank, packet, stream,
                                                staging, receipt, upload_flag);
    }, nb::call_guard<nb::gil_scoped_release>());
}
