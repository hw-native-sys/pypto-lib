// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>

#include <acl/acl_rt.h>
#include <hccl/hccl_ccu_res.h>
#include <hccl/hccl_channel.h>
#include <hccl/hccl_comm.h>
#include <hccl/hccl_rank_graph.h>
#include <hccl/hccl_res.h>
#include <hcomm/ccu/ccu_launch.h>
#include <hcomm/ccu/ccu_primitives.hpp>
#include <hcomm/ccu/ccu_res.h>

namespace {
namespace c = hcomm::ccu;
constexpr unsigned MaxLinks = 3;
constexpr unsigned Lanes = 8;
constexpr unsigned Interleave = 8;
constexpr unsigned Slice = 32768;
constexpr int Arguments = 15;
constexpr uint32_t Schedule = 6; // hcclOpExpansionMode in HcclCommConfig
constexpr char Tag[] = "KimiTP";

#define CHECK(call)                                                                                            \
    do {                                                                                                       \
        auto status = (call);                                                                                  \
        if (status != 0) {                                                                                     \
            std::fprintf(stderr, "Kimi TP %s failed (%d)\n", #call, int(status));                              \
            return status;                                                                                     \
        }                                                                                                      \
    } while (0)

struct Program {
    ChannelHandle channel;
    int group;
};

struct Domain {
    HcclComm comm = nullptr;
    ThreadHandle thread = 0;
    CcuKernelHandle program[3]{};
    ~Domain() {
        if (comm)
            HcclCommDestroy(comm);
    }
};

// The two physical ranks own slots 0 and 1. The remaining slots all travel
// to the same peer. A zero source stride broadcasts one row block.
CcuResult move_blocks(CcuKernelArg arg) {
    const auto &plan = *static_cast<Program *>(arg);
    auto link = plan.channel;
    auto peer = c::GetResByChannel<c::Variable>(link, 1);
    auto peer_key = c::GetResByChannel<c::Variable>(link, 2);
    c::Variable input, self, output, input_key, output_key, block, first, tail, stride, first_offset,
        tail_offset;
    c::Variable len, step, parallel, offsets;
    CHECK(c::LoadArg(input, 0));
    CHECK(c::LoadArg(self, 1));
    CHECK(c::LoadArg(output, 2));
    CHECK(c::LoadArg(input_key, 3));
    CHECK(c::LoadArg(output_key, 4));
    CHECK(c::LoadArg(block, 5));
    CHECK(c::LoadArg(first, 6));
    CHECK(c::LoadArg(tail, 7));
    CHECK(c::LoadArg(stride, 8));
    CHECK(c::LoadArg(first_offset, 9));
    CHECK(c::LoadArg(tail_offset, 10));
    CHECK(c::LoadArg(len, 11));
    CHECK(c::LoadArg(step, 12));
    CHECK(c::LoadArg(parallel, 13));
    CHECK(c::LoadArg(offsets, 14));
    CHECK(c::WriteVariableWithNotify(link, output, 1, 0, 2));
    CHECK(c::WriteVariableWithNotify(link, output_key, 2, 0, 4));
    CHECK(c::NotifyWait(link, 0, 6));

    c::LocalAddr src;
    c::RemoteAddr dst;
    src.token = input_key;
    dst.token = peer_key;
    src.addr = first;
    dst.addr = peer;
    dst.addr += first_offset;
    c::Event sent;
    CHECK(c::Write(link, dst, src, block, sent, 1));
    if (plan.group > 2) {
        src.addr = tail;
        dst.addr = peer;
        dst.addr += tail_offset;
        for (int slot = 2; slot < plan.group; ++slot) {
            CHECK(c::Write(link, dst, src, block, sent, 1u << (slot - 1)));
            if (slot + 1 < plan.group) {
                dst.addr += block;
                src.addr += stride;
            }
        }
    }

    // The RS Vector kernel reads the local input directly.
    c::LocalAddr from, mine;
    c::Array<c::Event> events(Lanes);
    c::Array<c::CcuBuffer> buffers(Lanes * Interleave);
    c::Func copy([&]() {
        c::LocalCopy(buffers[0], from, len, events[0]);
        c::EventWait(events[0]);
        c::LocalCopy(mine, buffers[0], len, events[0]);
        c::EventWait(events[0]);
    });
    c::Loop loop(step, copy);
    CCU_IF(len != 0) {
        from.addr = input;
        from.token = input_key;
        mine.addr = self;
        mine.token = output_key;
        c::LoopGroup local(parallel, offsets, Lanes, {loop});
    }
    CHECK(c::EventWait(sent, (1u << (plan.group - 1)) - 1));
    CHECK(c::NotifyRecord(link, 0, 8));
    CHECK(c::NotifyWait(link, 0, 8));
    return CCU_SUCCESS;
}

struct Links {
    HcclChannelDesc path[MaxLinks];
    uint32_t die[MaxLinks]{};
    uint32_t weight[MaxLinks]{};
    unsigned count = 0;
};

int find_links(HcclComm comm, uint32_t rank, Links &links) {
    uint32_t *layers = nullptr, levels = 0;
    CHECK(HcclRankGraphGetLayers(comm, &layers, &levels));
    CHECK(HcclChannelDescInit(links.path, MaxLinks));
    for (unsigned level = 0; level < 2; ++level) {
        if (!layers || std::find(layers, layers + levels, level) == layers + levels)
            continue;
        CommLink *options = nullptr;
        uint32_t count = 0;
        CHECK(HcclRankGraphGetLinks(comm, level, rank, 1 - rank, &options, &count));
        unsigned first = links.count;
        for (unsigned i = 0; i < count && links.count < MaxLinks; ++i) {
            auto &edge = options[i];
            if (edge.linkAttr.linkProtocol != COMM_PROTOCOL_UB_CTP)
                continue;
            uint32_t die = 0, weight = 0;
            CHECK(HcclRankGraphGetEndpointInfo(comm, rank, &edge.srcEndpointDesc, ENDPOINT_ATTR_DIE_ID,
                                               sizeof(die), &die));
            if (std::find(links.die + first, links.die + links.count, die) != links.die + links.count)
                continue;
            CHECK(HcclRankGraphGetEndpointInfo(comm, rank, &edge.srcEndpointDesc, ENDPOINT_ATTR_BW_COEFF,
                                               sizeof(weight), &weight));
            if (!weight || weight > 1024)
                return HCCL_E_PARA;
            links.weight[links.count] = level ? weight : 1;
            links.die[links.count] = die;
            auto &path = links.path[links.count++];
            path.remoteRank = 1 - rank;
            path.channelProtocol = COMM_PROTOCOL_UB_CTP;
            path.localEndpoint = edge.srcEndpointDesc;
            path.remoteEndpoint = edge.dstEndpointDesc;
            if (!level)
                break;
        }
    }
    return links.count ? HCCL_SUCCESS : HCCL_E_NOT_SUPPORT;
}

int register_programs(Domain &d, aclrtStream stream, const Links &links) {
    const unsigned best = std::max_element(links.weight, links.weight + links.count) - links.weight;
    auto path = links.path[best];
    path.notifyNum = 3;
    Program arg{};
    CHECK(HcclChannelAcquire(d.comm, COMM_ENGINE_CCU, &path, 1, &arg.channel));
    CHECK(HcclThreadAcquireWithStream(d.comm, COMM_ENGINE_CCU, stream, 0, &d.thread));
    CcuInsHandle engine = 0;
    uint32_t count = 1;
    CHECK(HcclCommQueryCcuIns(d.comm, &engine, &count));
    if (!engine || count != 1)
        return HCCL_E_UNAVAIL;
    const void *args[] = {&arg};
    const char *names[] = {"KimiTP2", "KimiTP8", "KimiTP16"};
    const int groups[] = {2, 8, 16};
    for (int i = 0; i < 3; ++i) {
        arg.group = groups[i];
        CHECK(HcommCcuKernelRegisterStart(engine));
        auto fn = reinterpret_cast<const void *>(move_blocks);
        CHECK(HcommCcuKernelRegister(engine, links.die[best], names[i], fn, args, 1, &d.program[i]));
        CHECK(HcommCcuKernelRegisterEnd(engine));
    }
    return 0;
}

int register_memory(Domain &d, Links &links, void *buffer, uint64_t bytes, uint64_t *desc) {
    CommMem mem{};
    mem.type = COMM_MEM_TYPE_DEVICE;
    mem.addr = buffer;
    mem.size = bytes;
    HcclMemHandle handle = nullptr;
    CHECK(HcclCommMemReg(d.comm, Tag, &mem, &handle));
    for (unsigned i = 0; i < links.count; ++i) {
        links.path[i].memHandles = &handle;
        links.path[i].memHandleNum = 1;
    }
    ChannelHandle channels[MaxLinks]{};
    CHECK(HcclChannelAcquire(d.comm, COMM_ENGINE_AIV, links.path, links.count, channels));
    for (unsigned i = 0; i < links.count; ++i) {
        uint32_t count = 0;
        CommMem *remote = nullptr;
        char **tags = nullptr;
        CHECK(HcclChannelGetRemoteMems(d.comm, channels[i], &count, &remote, &tags));
        uint64_t target = 0;
        for (unsigned j = 0; j < count; ++j) {
            if ((count == 1 || (tags && tags[j] && std::strcmp(Tag, tags[j]) == 0)) && remote[j].size == bytes)
                target = reinterpret_cast<uint64_t>(remote[j].addr);
        }
        if (!target || !channels[i])
            return HCCL_E_NOT_FOUND;
        desc[2 * i] = channels[i];
        desc[2 * i + 1] = target;
    }
    return 0;
}
} // namespace

extern "C" int tp_root_size() {
    return sizeof(HcclRootInfo);
}
extern "C" int tp_root(HcclRootInfo *root) {
    return HcclGetRootInfo(root);
}

extern "C" int tp_open(Domain **out, const HcclRootInfo *root, int rank, aclrtStream stream, void *buffer,
                       uint64_t bytes, void *table, uint32_t *weights) {
    auto d = std::make_unique<Domain>();
    HcclCommConfig config{};
    HcclCommConfigInit(&config);
    config.hcclOpExpansionMode = Schedule;
    CHECK(HcclCommInitRootInfoConfig(2, root, rank, &config, &d->comm));
    Links links;
    CHECK(find_links(d->comm, rank, links));
    CHECK(register_programs(*d, stream, links));
    uint64_t desc[2 * MaxLinks]{};
    CHECK(register_memory(*d, links, buffer, bytes, desc));
    CHECK(aclrtMemcpy(table, sizeof(desc), desc, sizeof(desc), ACL_MEMCPY_HOST_TO_DEVICE));
    std::copy_n(links.weight, MaxLinks, weights);
    *out = d.release();
    return 0;
}

extern "C" int tp_close(Domain *d) {
    CHECK(HcclCommDestroy(d->comm));
    d->comm = nullptr;
    delete d;
    return 0;
}

extern "C" int tp_ccu(Domain *d, uint64_t x, uint64_t y, unsigned rank, int op, int group, uint64_t bytes,
                      uint64_t tile, uint64_t lanes) {
    if (!tile || !lanes)
        return HCCL_E_PARA;
    uint64_t iters = bytes / (lanes * tile);
    if (!iters || iters >= 8192 || iters * lanes * tile != bytes || tile > Slice || lanes > Lanes)
        return HCCL_E_PARA;
    const bool gather = op == 0 || op == 4;
    const bool scatter = op == 1 || op == 4;
    uint64_t src_key = 0, dst_key = 0;
    CHECK(HcommCcuGetMemToken(x, gather ? bytes : group * bytes, &src_key));
    CHECK(HcommCcuGetMemToken(y, (group - scatter) * bytes, &dst_key));

    // CCU V1 encodes iteration count in 13 bits and the lane count minus one in 7 bits.
    const uint64_t loop = (lanes * tile << 13) | iters;
    const uint64_t parallel = ((lanes - 1) << 55) | (1ull << 41);
    const uint64_t offsets = (tile << 21) | (Interleave << 10) | 1;
    uint64_t args[Arguments] = {x + (gather ? 0 : rank * bytes),
                                y + rank * bytes,
                                y,
                                src_key,
                                dst_key,
                                bytes,
                                x + (gather ? 0 : (1 - rank) * bytes),
                                x + (gather || group == 2 ? 0 : 2 * bytes),
                                gather ? 0 : bytes,
                                scatter ? 0 : rank * bytes,
                                (scatter ? 1 : 2) * bytes,
                                scatter ? 0 : tile,
                                loop,
                                parallel,
                                offsets};
    int slot = group == 2 ? 0 : group == 8 ? 1 : 2;
    return HcommCcuKernelLaunch(d->thread, d->program[slot], args, Arguments);
}
