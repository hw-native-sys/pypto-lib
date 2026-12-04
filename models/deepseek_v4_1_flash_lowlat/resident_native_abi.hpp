// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.


#pragma once

#include <cstddef>
#include "resident_native_device.hpp"
#include "resident_native_target.hpp"
#include "tensor.h"

#define RESIDENT_LAYOUT(Type, Size, Alignment) \
    static_assert(sizeof(Type) == Size && alignof(Type) == Alignment, #Type " layout changed")
#define RESIDENT_FIELD(Type, Field, Offset, Width) \
    static_assert(offsetof(Type, Field) == Offset && sizeof(Type::Field) == Width, #Type "." #Field " changed")

namespace resident {
RESIDENT_LAYOUT(SegmentPacket, 24, 8);
RESIDENT_FIELD(SegmentPacket, layers, 0, 8);
RESIDENT_FIELD(SegmentPacket, receipts, 8, 8);
RESIDENT_FIELD(SegmentPacket, version, 16, 4);
RESIDENT_FIELD(SegmentPacket, count, 20, 4);

RESIDENT_LAYOUT(LayerPacket, 72, 8);
RESIDENT_FIELD(LayerPacket, mk1, 0, 8);
RESIDENT_FIELD(LayerPacket, mk2, 8, 8);
RESIDENT_FIELD(LayerPacket, attention_hc, 16, 8);
RESIDENT_FIELD(LayerPacket, ffn_hc, 24, 8);
RESIDENT_FIELD(LayerPacket, attention_send, 32, 8);
RESIDENT_FIELD(LayerPacket, attention_post, 40, 8);
RESIDENT_FIELD(LayerPacket, moe_send, 48, 8);
RESIDENT_FIELD(LayerPacket, moe_post, 56, 8);
RESIDENT_FIELD(LayerPacket, prepare_input, 64, 8);

RESIDENT_LAYOUT(ResidentLayerPacket, 88, 8);
RESIDENT_FIELD(ResidentLayerPacket, base, 0, 72);
RESIDENT_FIELD(ResidentLayerPacket, attention_norm, 72, 8);
RESIDENT_FIELD(ResidentLayerPacket, next_norm, 80, 8);

RESIDENT_LAYOUT(TargetPacket, 128, 8);
RESIDENT_FIELD(TargetPacket, prefix, 0, 24);
RESIDENT_FIELD(TargetPacket, prepare, 24, 8);
RESIDENT_FIELD(TargetPacket, embed, 32, 8);
RESIDENT_FIELD(TargetPacket, identity, 40, 8);
RESIDENT_FIELD(TargetPacket, head, 48, 8);
RESIDENT_FIELD(TargetPacket, epoch_source, 56, 8);
RESIDENT_FIELD(TargetPacket, epoch_snapshot, 64, 8);
RESIDENT_FIELD(TargetPacket, acceptance, 72, 8);
RESIDENT_FIELD(TargetPacket, draft, 80, 8);
RESIDENT_FIELD(TargetPacket, commit, 88, 8);
RESIDENT_FIELD(TargetPacket, hc_notice, 96, 8);
RESIDENT_FIELD(TargetPacket, hc_squares, 104, 8);
RESIDENT_FIELD(TargetPacket, hc_epoch, 112, 8);
RESIDENT_FIELD(TargetPacket, head_slabs, 120, 8);

RESIDENT_LAYOUT(CompactTargetPacket, 136, 8);
RESIDENT_FIELD(CompactTargetPacket, target, 0, 128);
RESIDENT_FIELD(CompactTargetPacket, decode_receipt, 128, 8);

RESIDENT_LAYOUT(DecodeTargetPacket, 144, 8);
RESIDENT_FIELD(DecodeTargetPacket, compact, 0, 136);
RESIDENT_FIELD(DecodeTargetPacket, upload_flag, 136, 8);

RESIDENT_LAYOUT(TargetLayer, 128, 8);
RESIDENT_FIELD(TargetLayer, layer, 0, 88);
RESIDENT_FIELD(TargetLayer, source, 88, 8);
RESIDENT_FIELD(TargetLayer, source_query, 96, 8);
RESIDENT_FIELD(TargetLayer, source_score, 104, 8);
RESIDENT_FIELD(TargetLayer, engram, 112, 8);
RESIDENT_FIELD(TargetLayer, tap, 120, 8);

#ifdef __CCE_AICORE__
using dsv41::aux::Mesh;
using dsv41::aux::VocabJoin;
using dsv41::aux::MarkovArgs;
RESIDENT_LAYOUT(Mesh, 48, 8);
RESIDENT_FIELD(Mesh, inbox, 0, 8);
RESIDENT_FIELD(Mesh, flags, 8, 8);
RESIDENT_FIELD(Mesh, context, 16, 8);
RESIDENT_FIELD(Mesh, fault, 24, 8);
RESIDENT_FIELD(Mesh, rank, 32, 4);
RESIDENT_FIELD(Mesh, ranks, 36, 4);
RESIDENT_FIELD(Mesh, epoch, 40, 4);
RESIDENT_FIELD(Mesh, phase, 44, 4);

RESIDENT_LAYOUT(VocabJoin, 48, 8);
RESIDENT_FIELD(VocabJoin, fold, 0, 8);
RESIDENT_FIELD(VocabJoin, scores, 8, 8);
RESIDENT_FIELD(VocabJoin, ids, 16, 8);
RESIDENT_FIELD(VocabJoin, local, 24, 8);
RESIDENT_FIELD(VocabJoin, winner_scores, 32, 8);
RESIDENT_FIELD(VocabJoin, winner_ids, 40, 8);

RESIDENT_LAYOUT(DraftArgs, 224, 8);
RESIDENT_FIELD(DraftArgs, main, 0, 48);
RESIDENT_FIELD(DraftArgs, main_quant, 48, 8);
RESIDENT_FIELD(DraftArgs, main_project, 56, 8);
RESIDENT_FIELD(DraftArgs, main_partial, 64, 8);
RESIDENT_FIELD(DraftArgs, main_gather, 72, 8);
RESIDENT_FIELD(DraftArgs, main_rms, 80, 8);
RESIDENT_FIELD(DraftArgs, context_quant, 88, 8);
RESIDENT_FIELD(DraftArgs, context_project, 96, 24);
RESIDENT_FIELD(DraftArgs, context_publish, 120, 24);
RESIDENT_FIELD(DraftArgs, embed, 144, 8);
RESIDENT_FIELD(DraftArgs, identity, 152, 8);
RESIDENT_FIELD(DraftArgs, layers, 160, 8);
RESIDENT_FIELD(DraftArgs, head, 168, 8);
RESIDENT_FIELD(DraftArgs, markov, 176, 8);
RESIDENT_FIELD(DraftArgs, enabled, 184, 8);
RESIDENT_FIELD(DraftArgs, main_full, 192, 8);
RESIDENT_FIELD(DraftArgs, main_rms_all, 200, 8);
RESIDENT_FIELD(DraftArgs, context_quant_all, 208, 8);
RESIDENT_FIELD(DraftArgs, head_slabs, 216, 8);

RESIDENT_LAYOUT(MarkovArgs, 408, 8);
RESIDENT_FIELD(MarkovArgs, mesh, 0, 48);
RESIDENT_FIELD(MarkovArgs, score, 48, 40);
RESIDENT_FIELD(MarkovArgs, confidence, 88, 40);
RESIDENT_FIELD(MarkovArgs, select, 128, 240);
RESIDENT_FIELD(MarkovArgs, embedding, 368, 8);
RESIDENT_FIELD(MarkovArgs, previous_weight, 376, 8);
RESIDENT_FIELD(MarkovArgs, anchor, 384, 8);
RESIDENT_FIELD(MarkovArgs, enabled, 392, 8);
RESIDENT_FIELD(MarkovArgs, receipt, 400, 8);

#endif

RESIDENT_LAYOUT(DecodeReceipt, 128, 8);
RESIDENT_FIELD(DecodeReceipt, device_begin, 0, 8);
RESIDENT_FIELD(DecodeReceipt, device_end, 8, 8);
RESIDENT_FIELD(DecodeReceipt, live, 16, 4);
RESIDENT_FIELD(DecodeReceipt, position, 20, 4);
RESIDENT_FIELD(DecodeReceipt, count, 24, 4);
RESIDENT_FIELD(DecodeReceipt, anchor, 28, 4);
RESIDENT_FIELD(DecodeReceipt, accepted, 32, 4);
RESIDENT_FIELD(DecodeReceipt, can_draft, 36, 4);
RESIDENT_FIELD(DecodeReceipt, pending, 40, 20);
RESIDENT_FIELD(DecodeReceipt, target_core_ns, 60, 4);
RESIDENT_FIELD(DecodeReceipt, mk1_ns, 64, 8);
RESIDENT_FIELD(DecodeReceipt, mesh0_ns, 72, 8);
RESIDENT_FIELD(DecodeReceipt, mk2_ns, 80, 8);
RESIDENT_FIELD(DecodeReceipt, mesh1_ns, 88, 8);
RESIDENT_FIELD(DecodeReceipt, source_ns, 96, 8);
RESIDENT_FIELD(DecodeReceipt, draft_layers_ns, 104, 8);
RESIDENT_FIELD(DecodeReceipt, lm_markov_accept_ns, 112, 8);
RESIDENT_FIELD(DecodeReceipt, device_other_ns, 120, 8);

RESIDENT_LAYOUT(DispatchSlot, 192, 64);
RESIDENT_FIELD(DispatchSlot, receipt, 0, 128);
RESIDENT_FIELD(DispatchSlot, sequence, 128, 4);

RESIDENT_LAYOUT(PTOBufferHandle, 16, 8);
RESIDENT_FIELD(PTOBufferHandle, addr, 0, 8);
RESIDENT_FIELD(PTOBufferHandle, size, 8, 8);

RESIDENT_LAYOUT(Tensor, 128, 64);
RESIDENT_FIELD(Tensor, buffer, 0, 16);
RESIDENT_FIELD(Tensor, owner_task_id, 16, 8);
RESIDENT_FIELD(Tensor, start_offset, 24, 8);
RESIDENT_FIELD(Tensor, version, 32, 4);
RESIDENT_FIELD(Tensor, ndims, 36, 1);
RESIDENT_FIELD(Tensor, dtype, 37, 1);
RESIDENT_FIELD(Tensor, manual_dep, 38, 1);
RESIDENT_FIELD(Tensor, is_contiguous, 39, 1);
RESIDENT_FIELD(Tensor, address_space, 40, 1);
RESIDENT_FIELD(Tensor, shapes, 44, 20);
RESIDENT_FIELD(Tensor, extent_elem_cache, 64, 8);
RESIDENT_FIELD(Tensor, strides, 72, 20);

static_assert(TargetVersion == 4 && CompactTargetVersion == 5 && DecodeTargetVersion == 6 && DispatchBatch == 64);
} // namespace resident

#undef RESIDENT_FIELD
#undef RESIDENT_LAYOUT
