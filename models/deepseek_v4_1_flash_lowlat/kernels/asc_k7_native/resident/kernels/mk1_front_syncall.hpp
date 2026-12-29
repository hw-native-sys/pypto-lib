// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#pragma once

#include "../resident_target_geometry.hpp"

#include "mk1_stage_rms.hpp"
#include "mk1_stage_qnorm.hpp"
#include "mk1_stage_publish.hpp"
#include "mk1_stage_rope.hpp"
#include "mk1_qb_rope.hpp"
#include "mk1_qa_packed.hpp"

namespace mk1 {
using namespace dsv41;

constexpr int QaWidth = 1280;
constexpr int QbWidth = 4096;
constexpr int QbTile = 128;
constexpr int Rows = ::resident::TargetRows;
constexpr int Heads = 8;
constexpr int QNormReady = 10;
constexpr int QbInputGroup = 3;
constexpr int NormPanelOwners = 20;

__aicore__ inline int qnorm_panel_group(int block)
{
    if (block < Rows || block >= Rows + NormPanelOwners) return -1;
    return (block - Rows) / 8;
}
constexpr int Eps = 0x1e3ce508;

__aicore__ __attribute__((noinline, section(".text.unlikely.t8_rms"))) inline void
prepare_front_input(const int64_t* input, int block)
{
#ifdef __DAV_VEC__
    const int64_t rms[] = {input[0], input[1], input[2], input[3], input[4], input[5],
                           input[6], Rows, 1, Eps};
    mk1_stage_rms::run({rms, 2 * block + static_cast<int>(get_subblockid()), 2 * Clusters});
#endif
}

#ifdef __DAV_CUBE__
template <int K, bool PackedRight>
using QbStage = ProjectionStage<QbTile, K, 0, ProjectionSlot, PackedRight>;
static_assert(2 * ProjectionSlot + QbStage<256, true>::BScaleOffset + (256 / Group) * QbTile
              <= RouteFKeyBase);

constexpr int QbWeightPitch = 512 * QbTile + (512 / Group) * QbTile;
constexpr int QbActivationPitch = M * 512 + 512;
constexpr int EarlyQbHeadBase = RouteFKeyBase;
static_assert(EarlyQbHeadBase + QbWeightPitch <= 512 * 1024);
static_assert(2 * QbWeightPitch + QbWeightPitch / 2 <= PackedSlot);
static_assert(PackedSlot + 3 * QbActivationPitch <= 2 * PackedSlot);

template <int K, bool PackedRight, bool CompactWeights, bool EarlyQb = false>
__aicore__ inline void bind_qb(QbStage<K, PackedRight>& stage, int slot)
{
    if constexpr (CompactWeights) {
        const int activation = PackedSlot + slot * QbActivationPitch;
        const int weight = EarlyQb
            ? (slot == 0 ? EarlyQbHeadBase : (slot - 1) * QbWeightPitch)
            : slot * QbWeightPitch;
        TASSIGN(stage.activation, activation);
        TASSIGN(stage.activation_scale, activation + QbStage<K, PackedRight>::AScaleOffset);
        stage.bind_weight(weight);
        TASSIGN(stage.weight_scale, weight + K * QbTile);
    } else {
        stage.bind(slot);
    }
}

template <int K, bool PackedRight, bool CompactWeights, bool EarlyQb = false>
__aicore__ inline void compute_qb(QbStage<K, PackedRight>& stage, Acc<QbTile>& acc,
                                  MxCubePipeline& cube, int slot)
{
    if constexpr (CompactWeights) {
        bind_qb<K, PackedRight, true, EarlyQb>(stage, slot);
        wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(slot));
        for (int inner = 0; inner < K; inner += 256)
            cube.multiply<QbTile, K, 256>(acc, stage.activation, stage.activation_scale,
                                         stage.weight, stage.weight_scale, inner, inner);
    } else {
        stage.compute(acc, cube, slot);
    }
}

template <bool CompactWeights, bool EarlyQb = false, int K, bool PackedRight>
__aicore__ inline void preload(
    QbStage<K, PackedRight>& stage, __gm__ F* weight, __gm__ S* scale, int col, int offset, int slot)
{
    constexpr int SRows = K / Group;
    constexpr int KScale = QaWidth / Group;
    using BS = GM<S, SRows, QbTile, Layout::MX_B_NN>;
    bind_qb<K, PackedRight, CompactWeights, EarlyQb>(stage, slot);
    BS s(scale + col * KScale + (offset / Group) * 16, {SRows, QbTile}, {KScale, QbWidth});
    stage.load_weight(weight + col * QaWidth, QaWidth, QbWidth, offset);
    TLOAD(stage.weight_scale, s);
}

template <bool CompactWeights, bool EarlyQb = false, int K, bool PackedRight>
__aicore__ inline void load_q(
    QbStage<K, PackedRight>& stage, __gm__ F* q, __gm__ S* scale, int offset, int slot)
{
    using A = GM<F, M, K>;
    using AS = GM<S, M, K / Group, Layout::MX_A_ZZ>;
    bind_qb<K, PackedRight, CompactWeights, EarlyQb>(stage, slot);
    A a(q + offset, {M, K}, {M, QaWidth});
    AS s(scale + (offset / Group) * M, {M, K / Group}, {M, QaWidth / Group});
    TLOAD(stage.activation, a);
    TLOAD(stage.activation_scale, s);
    set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(slot));
}


template <bool PackedRight = false, bool CompactWeights = false, bool EarlyQb = false>
__aicore__ inline void qb_preload(mk1::StageArgs args, int block)
{
    auto* w = mk1::data<F>(args, 13);
    auto* s = mk1::data<S>(args, 14);
    const int col = block * QbTile;
    QbStage<512, PackedRight> stage;
    QbStage<256, PackedRight> tail;
    if constexpr (!EarlyQb) preload<CompactWeights>(stage, w, s, col, 0, 0);
    preload<CompactWeights, EarlyQb>(stage, w, s, col, 512, 1);
    preload<CompactWeights, EarlyQb>(tail, w, s, col, 1024, 2);
}

template <bool PackedRight, bool EarlyQb>
struct QbAfterFirstQa {
    __aicore__ void operator()(StageArgs args) const
    {
        // The four K512 MMA jobs have issued all reads from QA slot zero.
        // QB weights overwrite only this slot, while QA uses slots one/two.
        PtoSetWaitFlag<PIPE_MTE1, PIPE_MTE2>();
        qb_preload<PackedRight, true, EarlyQb>(args, args.block);
    }
};

template <bool PackedRight = false, bool StreamQb = false, bool EarlyQb = false, bool WaitInputGroups = StreamQb>
__aicore__ inline void qb_compute(mk1::StageArgs args, int block, bool local_rope = true)
{
    QbStage<512, PackedRight> stage;
    QbStage<256, PackedRight> tail;
    auto* q = mk1::data<F>(args, 11);
    auto* qs = mk1::data<S>(args, 12);
    Acc<QbTile> acc;
    TASSIGN(acc, 0);
    MxCubePipeline cube;
    cube.start();
    if constexpr (WaitInputGroups) wait_flag_dev(PIPE_MTE2, QbInputGroup);
    load_q<StreamQb, EarlyQb>(stage, q, qs, 0, 0);
    if constexpr (WaitInputGroups) wait_flag_dev(PIPE_MTE2, QbInputGroup + 1);
    load_q<StreamQb, EarlyQb>(stage, q, qs, 512, 1);
    if constexpr (WaitInputGroups) wait_flag_dev(PIPE_MTE2, QbInputGroup + 2);
    load_q<StreamQb, EarlyQb>(tail, q, qs, 1024, 2);
    compute_qb<512, PackedRight, StreamQb, EarlyQb>(stage, acc, cube, 0);
    compute_qb<512, PackedRight, StreamQb, EarlyQb>(stage, acc, cube, 1);
    compute_qb<256, PackedRight, StreamQb, EarlyQb>(tail, acc, cube, 2);
    cube.drain();
    if (local_rope && block % 4 == 3) {
        static_assert(QbTile == RopePanelCols);
        RopePanel panel;
        TASSIGN(panel, RopePanelUb);
        PtoSetWaitFlag<PIPE_M, PIPE_FIX>();
        constexpr auto lane = StreamQb ? AccToVecMode::SingleModeVec1 : AccToVecMode::SingleModeVec0;
        TEXTRACT<RopePanel, Acc<QbTile>, lane>(panel, acc, 0, 0);
        PtoSetWaitFlag<PIPE_FIX, PIPE_S>();
        return;
    }
    auto* out = mk1::data<bfloat16_t>(args, 15) + block * QbTile;
    store_acc(acc, out, QbWidth);
}
#endif

struct NoFrontOverlap {
    __aicore__ void projection() const {}
    __aicore__ void sidecar() const {}
    __aicore__ void coefficients() const {}
    __aicore__ void window_history() const {}
    __aicore__ void source_after_qb() const {}
};

// Raw uses Cube FFTS 8/9. Q retirement uses the AICOnly FFTS after
// each Cube's FIX stores and, on tail owners, after the AIV's RoPE store.
// Window uses an independent AIV FFTS 10 and local AIV1 -> Cube #7.
constexpr int RawQueryFlag = 8;
constexpr int RawKvFlag = 9;
constexpr int RawTailFlag = 10;
constexpr int RawTailLocal = 5;

__aicore__ inline int qa_raw_cohort(int block, bool local_qa)
{
    if (local_qa) return block < 8 ? RawKvFlag : block < 24 ? RawQueryFlag : RawTailFlag;
    return block < 16 ? RawQueryFlag : block < 24 ? RawKvFlag : RawTailFlag;
}
constexpr int RawLocal = 9;
constexpr int RopeRetired = 8;
constexpr int WindowAll = 10;
constexpr int WindowLocal = 7;
constexpr int InputRmsReady = 10;

struct NoFrontProbe {
    __aicore__ uint64_t begin() const { return 0; }
    __aicore__ void end(uint64_t, uint16_t) const {}
};

template <bool PackedRight = false, bool StreamFront = false, typename Overlap = NoFrontOverlap,
          typename Probe = NoFrontProbe, bool PipelineInput = false, bool GatedRms = PipelineInput,
          bool SplitQNorm = false, bool LocalQa = false, bool DraftRowQNorm = false, int VecRole = 0, bool SourceJoin = false>
__aicore__ inline void front(const int64_t* input, int block, bool rotate,
                            bool prenorm_ready = false, bool qkv_weights_ready = false, Overlap overlap = {},
                            bool isolated_attend_keys = false, Probe probe = {}, __gm__ float* inverse_scratch = nullptr,
                            bool input_rms_ready = false)
{
#ifdef __DAV_CUBE__
    const int64_t projection[] = {input[5], input[6], input[7], input[8], input[9], input[10],
        input[11], input[12], input[13], input[3], input[14], input[15], input[16], input[17],
        input[18], input[19]};
    const StageArgs args{projection, block, Clusters};
#endif
#ifdef __DAV_CUBE__
    if (!prenorm_ready && !qkv_weights_ready)
        qa_packed<true, false, PackedRight, false, LocalQa>(args, block);
    if constexpr (LocalQa) {
        // On a primed layer the first Q-B packet lives above the
        // Q-A/KV tail. H1 already emitted its load receipt.
        if (!qkv_weights_ready)
        {
            const auto start = probe.begin();
            QbStage<512, PackedRight> head;
            preload<true, true>(head, mk1::data<F>(args, 13), mk1::data<S>(args, 14),
                                block * QbTile, 0, 0);
            probe.end(start, 0x98);
        }
    }
#endif
#ifdef __DAV_VEC__
    const int sub = VecRole == 1 ? 0 : (VecRole == 2 ? 1 : static_cast<int>(get_subblockid()));
    constexpr bool allow_v0 = (VecRole != 2);
    constexpr bool allow_v1 = (VecRole != 1);
    const bool inverse_writer = allow_v0 && sub == 0 && (SplitQNorm ? block < Rows :
                                                     block >= NormPanelOwners && block < NormPanelOwners + Rows);
    const bool panel_writer = SplitQNorm ? allow_v1 && !DraftRowQNorm && sub == 1 && qnorm_panel_group(block) >= 0 :
                                                allow_v0 && sub == 0 && block < NormPanelOwners;
    if constexpr (PipelineInput) {
        if (!inverse_writer)
            ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0x0, mk1_stage_qnorm::InverseGroup));
    }
    if constexpr (StreamFront)
        if (!allow_v1 || sub != 1 || block >= Rows)
            ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0x0, WindowAll));
#elif defined(__DAV_CUBE__)
    if constexpr (SplitQNorm) {
        const int own = qa_raw_cohort(block, LocalQa);
        for (int flag = RawQueryFlag; flag <= RawTailFlag; ++flag)
            if (flag != own) ffts_cross_core_sync(PIPE_FIX, pto::getFFTSMsg(0x0, flag));
    } else if constexpr (StreamFront) {
        ffts_cross_core_sync(PIPE_FIX, pto::getFFTSMsg(0x0,
            block >= 16 && block < 24 ? RawQueryFlag : RawKvFlag));
    }
    if constexpr (SplitQNorm && !DraftRowQNorm) {
        const int panel_group = qnorm_panel_group(block);
        for (int group = 0; group < 3; ++group)
            if (group != panel_group)
                ffts_cross_core_sync(PIPE_FIX, pto::getFFTSMsg(0x0, QbInputGroup + group));
    }
#endif
    const auto rms_begin = probe.begin();
#ifdef __DAV_CUBE__
    // RMS workers [0,16), [16,48), [48,64) own the three activation K ranges.
    const int input_group = block < 8 ? 0 : block < 24 ? 1 : 2;
    if constexpr (GatedRms) {
        if (!prenorm_ready) {
            for (int group = 0; group < 3; ++group)
                if (group != input_group) ffts_cross_core_sync(PIPE_FIX, pto::getFFTSMsg(0x0, group));
        }
    }
#endif
    if (!prenorm_ready) {
        if (!input_rms_ready) prepare_front_input(input, block);
        if (input_rms_ready && StreamFront && LocalQa && SplitQNorm) {
#ifdef __DAV_CUBE__
            // The H1 producer already forwarded the two local stores
            // via FIX. Only activation MTE2 requires global visibility.
            wait_flag_dev(PIPE_MTE2, pto::SYNC_AIC_FLAG);
#endif
        } else
        if constexpr (StreamFront) {
#ifdef __DAV_VEC__
            if (!input_rms_ready || !DraftRowQNorm) {
                PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
                dsb(DSB_DDR);
                set_intra_block(PIPE_S, InputRmsReady);
            }
#elif defined(__DAV_CUBE__)
            if constexpr (GatedRms) {
                // Only FIX waits for the local writers. MTE2 can issue the
                // first K read once its cohort arrives, even on a late Cube.
                wait_intra_block(PIPE_FIX, InputRmsReady);
                wait_intra_block(PIPE_FIX, InputRmsReady + 16);
                ffts_cross_core_sync(PIPE_FIX, pto::getFFTSMsg(0x0, input_group));
            } else {
                wait_intra_block(PIPE_S, InputRmsReady);
                wait_intra_block(PIPE_S, InputRmsReady + 16);
                pto::SYNCALL<pto::SyncCoreType::AICOnly>();
                dsb(DSB_DDR);
            }
#endif
        } else {
            join();
        }
    }
    probe.end(rms_begin, 0x90);

#ifdef __DAV_CUBE__
    const auto qa_begin = probe.begin();
    if constexpr (SplitQNorm) {
        // TP8 keeps the main input-RMS rendezvous and acceleration carrier.
        qa_packed<false, false, PackedRight, false, LocalQa>(args, block, QbAfterFirstQa<PackedRight, LocalQa>{},
            input_rms_ready && LocalQa && !DraftRowQNorm);
    } else if (prenorm_ready && !qkv_weights_ready) {
        qa_packed<false, true, PackedRight>(args, block);
    } else if constexpr (GatedRms) {
        if (prenorm_ready) qa_packed<false, false, PackedRight>(args, block);
        else qa_packed<false, false, PackedRight, true>(args, block);
    } else qa_packed<false, false, PackedRight>(args, block);
    probe.end(qa_begin, 0x91);
    if constexpr (StreamFront) {
        dsb(DSB_DDR);
        const int raw_flag = SplitQNorm ? qa_raw_cohort(block, LocalQa) :
            block >= 16 && block < 24 ? RawKvFlag : RawQueryFlag;
        ffts_cross_core_sync(PIPE_FIX, pto::getFFTSMsg(0x0, raw_flag));
        // Q-A's store_acc has drained this Cube's L1 readers. Overlap the
        // Q-B weight DMA with peer raw retirement and the row normalization.
        if constexpr (!SplitQNorm) qb_preload<PackedRight>(args, block);
    }
    overlap.projection();
#elif defined(__DAV_VEC__)
    overlap.sidecar();
    if constexpr ((SplitQNorm && allow_v1) || (!SplitQNorm && allow_v0)) {
        if ((SplitQNorm && panel_writer) || (!SplitQNorm && sub == 0)) {
            const int64_t norm[] = {input[11], input[13], input[3], input[14], input[15], input[16], Rows, Eps};
            mk1_stage_qnorm::stage_gain({norm, SplitQNorm ? block - Rows : block, Clusters});
        }
    }
    if constexpr (allow_v1) {
        if (sub == 1 && block < 2) {
            const StageArgs front_args{input, block, Clusters};
            mk1_stage_qnorm::pad_rows(mk1::data<bfloat16_t>(front_args, 14), mk1::data<F>(front_args, 15),
                                      mk1::data<uint8_t>(front_args, 16), Rows, block);
            pipe_barrier(PIPE_MTE3);
        }
    }
#endif
    const auto raw_begin = probe.begin();
    if constexpr (!StreamFront) {
        join();
    } else {
#ifdef __DAV_CUBE__
        if constexpr (SplitQNorm) {
            if (block < Rows) {
                wait_flag_dev(PIPE_S, RawKvFlag);
                set_intra_block(PIPE_S, RawLocal + 16);
                wait_flag_dev(PIPE_S, RawQueryFlag);
                set_intra_block(PIPE_S, RawLocal);
                wait_flag_dev(PIPE_S, RawTailFlag);
                set_intra_block(PIPE_S, RawTailLocal);
            } else {
                const int panel = block - Rows;
                const int first = panel >= 16 && panel < NormPanelOwners ? RawTailFlag : RawQueryFlag;
                wait_flag_dev(PIPE_S, first);
                // Draft's whole-row QNorm has no second-AIV panel reader here.
                // A credit left pending can satisfy the next Target's RawLocal wait.
                if constexpr (!DraftRowQNorm) {
                    if (panel < NormPanelOwners && (!LocalQa || panel >= 16))
                        set_intra_block(PIPE_S, RawLocal + 16);
                }
                wait_flag_dev(PIPE_S, first == RawTailFlag ? RawQueryFlag : RawTailFlag);
                wait_flag_dev(PIPE_S, RawKvFlag);
            }
        } else {
            if (block < Rows) {
                wait_flag_dev(PIPE_S, RawKvFlag);
                set_intra_block(PIPE_S, RawLocal + 16);
                wait_flag_dev(PIPE_S, RawQueryFlag);
            } else {
                wait_flag_dev(PIPE_S, RawQueryFlag);
                wait_flag_dev(PIPE_S, RawKvFlag);
            }
            set_intra_block(PIPE_S, RawLocal);
        }
#elif defined(__DAV_VEC__)
        if (SplitQNorm ? (panel_writer && (!LocalQa || block >= Rows + 16)) || (sub == 1 && block < Rows)
                               : sub == 0 || block < Rows)
            wait_intra_block(PIPE_S, RawLocal);
#endif
    }
    probe.end(raw_begin, 0x92);
    const auto qnorm_begin = probe.begin();

#ifdef __DAV_CUBE__
    if constexpr (!StreamFront) qb_preload<PackedRight>(args, block);
#elif defined(__DAV_VEC__)
    overlap.coefficients();
    if constexpr (SplitQNorm) {
        if constexpr (allow_v0) {
            if (inverse_writer) {
                const StageArgs front_args{input, block, Clusters};
                if constexpr (DraftRowQNorm) {
                    const int64_t norm[] = {input[11], input[13], input[3], input[14], input[15], input[16], Rows, Eps};
                    mk1_stage_qnorm::run_draft_row({norm, block, Rows}, block, RawLocal, RawTailLocal);
                } else {
                    mk1_stage_qnorm::write_inverse_split(mk1::data<bfloat16_t>(front_args, 11),
                        inverse_scratch, block, mk1::float_arg(Eps), RawLocal, RawTailLocal);
                }
                PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
                dsb(DSB_DDR);
                ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0x0, mk1_stage_qnorm::InverseGroup));
            }
        }
        if constexpr (allow_v1) {
            if (panel_writer) {
                const int64_t norm[] = {input[11], input[13], input[3], input[14], input[15], input[16], Rows, Eps};
                if (LocalQa && block < Rows + 16) {
                    wait_intra_block(PIPE_V, QaPanelLocal);
                    mk1_stage_qnorm::run<true, true>({norm, block - Rows, NormPanelOwners}, true, true, inverse_scratch);
                } else {
                    mk1_stage_qnorm::run<true>({norm, block - Rows, NormPanelOwners}, true, true, inverse_scratch);
                }
                PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
                dsb(DSB_DDR);
                set_intra_block(PIPE_S, QNormReady);
            }
        }
    }
    if constexpr (!SplitQNorm && allow_v0) {
        if (sub == 0) {
            const int64_t norm[] = {input[11], input[13], input[3], input[14], input[15], input[16], Rows, Eps};
            if constexpr (PipelineInput) {
                if (block >= 20 && block < 20 + Rows) {
                    const StageArgs front_args{input, block, Clusters};
                    mk1_stage_qnorm::write_inverse(mk1::data<bfloat16_t>(front_args, 11),
                                                  inverse_scratch, block - 20, mk1::float_arg(Eps));
                    PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
                    dsb(DSB_DDR);
                    ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0x0, mk1_stage_qnorm::InverseGroup));
                } else if (block < 20) {
                    mk1_stage_qnorm::run<true>({norm, block, Clusters}, true, true, inverse_scratch);
                }
            } else {
                mk1_stage_qnorm::run({norm, block, Clusters}, true);
            }
            // Payload and E8M0 scale stores use the same MTE3 completion edge.
            set_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
            wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
            dsb(DSB_DDR);
            set_intra_block(PIPE_S, QNormReady);
        }
    }
    if constexpr (allow_v1) {
        if (sub == 1 && block < Rows) {
            const int64_t publish[] = {input[12], input[20], input[21], input[22], input[23], input[24], Rows};
            if constexpr (StreamFront) mk1_stage_publish::run_native_i32({publish, block, Rows});
            else mk1_stage_publish::run({publish, block, Rows});
            if constexpr (StreamFront) {
                PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
                dsb(DSB_DDR);
                ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0x0, WindowAll));
            }
        }
    }
    if constexpr (DraftRowQNorm) {
        wait_flag_dev(PIPE_S, mk1_stage_qnorm::InverseGroup);
        if constexpr (allow_v0) {
            if (sub == 0) set_intra_block(PIPE_S, QNormReady);
        }
    }
#endif
#ifdef __DAV_CUBE__
    if constexpr (DraftRowQNorm) {
        wait_intra_block(PIPE_S, QNormReady);
    } else if constexpr (SplitQNorm) {
        const int panel_group = qnorm_panel_group(block);
        if (panel_group >= 0) {
            wait_intra_block(PIPE_FIX, QNormReady + 16);
            ffts_cross_core_sync(PIPE_FIX, pto::getFFTSMsg(0x0, QbInputGroup + panel_group));
        }
    } else {
        wait_intra_block(PIPE_S, QNormReady);
        pto::SYNCALL<pto::SyncCoreType::AICOnly>();
    }
#endif
    probe.end(qnorm_begin, 0x93);
    const auto qb_begin = probe.begin();

#ifdef __DAV_CUBE__
    qb_compute<PackedRight, SplitQNorm, LocalQa, SplitQNorm && !DraftRowQNorm>(args, block, !rotate);
    probe.end(qb_begin, 0x94);
    const auto ready_begin = probe.begin();
    if constexpr (StreamFront) {
        if (LocalQa || !isolated_attend_keys) {
            PtoSetWaitFlag<PIPE_MTE1, PIPE_S>();
            set_intra_block(PIPE_S, QbL1Retired);
            set_intra_block(PIPE_S, QbL1Retired + 16);
        }
    }
    if (!rotate && block % 4 == 3) {
        constexpr int LaneOffset = SplitQNorm ? 16 : 0;
        set_intra_block(PIPE_S, LocalRopeReady + LaneOffset);
    }
    if constexpr (SplitQNorm) overlap.source_after_qb();
    if constexpr (StreamFront && !DraftRowQNorm) {
        if constexpr (SourceJoin) {
            // The local V1 publication includes the last RoPE store and
            // Query4. Reindex has eight additional V0 plan writers.
            wait_intra_block(PIPE_S, WindowLocal + 16);
            if (overlap.bridge.layer_id > 20 && block < Rows) wait_intra_block(PIPE_S, WindowLocal);
            dsb(DSB_DDR);
            ffts_cross_core_sync(PIPE_FIX, pto::getFFTSMsg(0, pto::SYNC_AIC_FLAG));
            wait_flag_dev(PIPE_S, pto::SYNC_AIC_FLAG);
            set_intra_block(PIPE_S, 13);
            set_intra_block(PIPE_S, 29);
        } else {
            constexpr int LaneOffset = SplitQNorm ? 16 : 0;
            if (!rotate && block % 4 == 3) wait_intra_block(PIPE_S, RopeRetired + LaneOffset);
            dsb(DSB_DDR);
            pto::SYNCALL<pto::SyncCoreType::AICOnly>();
            wait_intra_block(PIPE_S, WindowLocal + 16);
            dsb(DSB_DDR);
        }
    }
    probe.end(ready_begin, 0x96);
#elif defined(__DAV_VEC__)
    if constexpr ((SplitQNorm && allow_v1) || (!SplitQNorm && allow_v0)) {
        if (!rotate && block % 4 == 3 && sub == (SplitQNorm ? 1 : 0)) {
            qb_rotate_tail({input, block, Clusters});
            if constexpr (StreamFront && !SourceJoin) {
                PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
                dsb(DSB_DDR);
                set_intra_block(PIPE_S, RopeRetired);
            }
        }
    }
    probe.end(qb_begin, 0x95);
    const auto ready_begin = probe.begin();
    if constexpr (StreamFront) {
        if constexpr (PipelineInput) {
            if (!DraftRowQNorm && !panel_writer)
                wait_flag_dev(PIPE_S, mk1_stage_qnorm::InverseGroup);
        }
        if constexpr (SplitQNorm && allow_v0) {
            if (sub == 0) overlap.window_history();
        }
        wait_flag_dev(PIPE_S, WindowAll);
        if constexpr (allow_v1 && !SourceJoin) {
            if (sub == 1) set_intra_block(PIPE_S, WindowLocal);
        }
        if (LocalQa || !isolated_attend_keys) wait_intra_block(PIPE_S, QbL1Retired);
        if constexpr (SplitQNorm) overlap.source_after_qb();
        if constexpr (SourceJoin) {
            static_assert(SplitQNorm && LocalQa && !DraftRowQNorm && VecRole != 0);
            if (sub == 1 || (overlap.bridge.layer_id > 20 && block < Rows)) {
                PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
                dsb(DSB_DDR);
                set_intra_block(PIPE_S, WindowLocal);
            }
            wait_intra_block(PIPE_S, 13);
            dsb(DSB_DDR);
        }
    }
    probe.end(ready_begin, 0x96);
#endif
    if (rotate) {
        join();
#ifdef __DAV_VEC__
        const int64_t rope[] = {input[19], input[21], input[22], input[25], Heads, Rows, 0};
        mk1_stage_rope::run({rope, 2 * block + sub, 2 * Clusters});
#endif
    }
}
}
