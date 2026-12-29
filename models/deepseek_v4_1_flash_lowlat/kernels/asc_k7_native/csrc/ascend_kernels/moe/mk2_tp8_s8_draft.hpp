// Copyright (c) PyPTO Contributors.
// M5 split: post-40L Draft leaf dispatch and bridge entry points.
#pragma once
namespace dsv41_k7::moe {
__aicore__ void prepare_draft_moe_token(uint64_t moe_pkt, int token)
{
#ifdef __DAV_VEC__
    grouped_w13::prepare_front(reinterpret_cast<__gm__ int64_t*>(moe_pkt), token);
#endif
}

__aicore__ inline uint32_t issue_draft_w13(uint64_t moe_pkt, int cluster, bool queued)
{
#if defined(__DAV_CUBE__)
    auto* args = reinterpret_cast<__gm__ int64_t*>(moe_pkt);
    if (!track3::stripe_configured(args)) {
        if (queued) wait_flag_dev(PIPE_MTE2, dsv41_k7::TargetMoeContract::kDraftW13Ffts);
        track3::write_fault(args, cluster, 0, -101);
        return 0;
    }
    if (args[kW2BurstLayoutArg] != kW2BurstLayout) {
        if (queued) wait_flag_dev(PIPE_MTE2, dsv41_k7::TargetMoeContract::kDraftW13Ffts);
        track3::write_fault(args, cluster, 0, -104);
        return 0;
    }
    return track3::moe::draft_direct::run_w13_cube(args, cluster, queued);
#else
    (void)moe_pkt; (void)cluster;
    return 0;
#endif
}

__aicore__ uint32_t run_draft_w13_cube(uint64_t moe_pkt, int cluster)
{
    return issue_draft_w13(moe_pkt, cluster, false);
}

__aicore__ uint32_t run_draft_w13_queued(uint64_t moe_pkt, int cluster)
{
    return issue_draft_w13(moe_pkt, cluster, true);
}

__aicore__ void run_draft_w2_cube(uint64_t moe_pkt, int cluster, uint32_t count)
{
#if defined(__DAV_CUBE__)
    track3::moe::draft_direct::run_w2_cube(reinterpret_cast<__gm__ int64_t*>(moe_pkt),
                                           cluster, static_cast<int>(count));
#else
    (void)moe_pkt; (void)cluster; (void)count;
#endif
}

__aicore__ uint32_t run_draft_mk2_tp8_s8(uint64_t moe_pkt, int cluster, int role) {
    auto* args = reinterpret_cast<__gm__ int64_t*>(moe_pkt);
    if (!track3::stripe_configured(args)) {
        track3::write_fault(args, cluster, role, -101);
        return 0;
    }
    if (args[kW2BurstLayoutArg] != kW2BurstLayout) {
        track3::write_fault(args, cluster, role, -104);
        return 0;
    }
    if (args[dsv41_k7::draft::kPipelineLayoutArg] == 2)
        return track3::moe::draft_direct::run(args, cluster, role);
    return track3::moe::run(args, cluster, role, track3::StripePublisher{args});
}
}  // namespace dsv41_k7::moe
