# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Version 1 of the little-endian resident packet and binding ABI."""

from dataclasses import dataclass
from struct import Struct, calcsize


@dataclass(frozen=True)
class Layout:
    alignment: int
    fields: tuple[tuple[str, str], ...]
    padding: str = ""

    @property
    def packer(self):
        return Struct("<" + "".join(fmt for _, fmt in self.fields) + self.padding)

    def record(self):
        fields = {}
        offset = 0
        for name, fmt in self.fields:
            if name:
                fields[name] = [offset, calcsize("<" + fmt)]
            offset += calcsize("<" + fmt)
        return {"size": self.packer.size, "alignment": self.alignment, "fields": fields}


def _words(names):
    return tuple((name, "Q") for name in names.split())


SEGMENT = Layout(8, (*_words("layers receipts"), ("version", "I"), ("count", "I")))
LAYER = Layout(8, _words("mk1 mk2 attention_hc ffn_hc attention_send attention_post moe_send moe_post prepare_input"))
RESIDENT_LAYER = Layout(8, (("base", "72s"), *_words("attention_norm next_norm")))
TARGET = Layout(8, (("prefix", "24s"), *_words(
    "prepare embed identity head epoch_source epoch_snapshot acceptance draft commit hc_notice hc_squares hc_epoch head_slabs"
)))
COMPACT = Layout(8, (("target", "128s"), ("decode_receipt", "Q")))
DECODE = Layout(8, (("compact", "136s"), ("upload_flag", "Q")))
TARGET_LAYER = Layout(8, (("layer", "88s"), *_words("source source_query source_score engram tap")))
MESH = Layout(8, (*_words("inbox flags context fault"), *((key, "I") for key in ("rank", "ranks", "epoch", "phase"))))
VOCAB_JOIN = Layout(8, _words("fold scores ids local winner_scores winner_ids"))
DRAFT = Layout(8, (("main", "48s"), *_words("main_quant main_project main_partial main_gather main_rms context_quant"),
                   ("context_project", "3Q"), ("context_publish", "3Q"),
                   *_words("embed identity layers head markov enabled main_full main_rms_all context_quant_all head_slabs")))
MARKOV = Layout(8, (("mesh", "48s"), ("score", "5Q"), ("confidence", "5Q"), ("select", "240s"),
                    *_words("embedding previous_weight anchor enabled receipt")))
RECEIPT = Layout(8, (*_words("device_begin device_end"),
                     *((key, "i") for key in ("live", "position", "count", "anchor", "accepted", "can_draft")),
                     ("pending", "5i"), ("target_core_ns", "I"),
                     *_words("mk1_ns mesh0_ns mk2_ns mesh1_ns source_ns draft_layers_ns lm_markov_accept_ns device_other_ns")))
MAPPED_SLOT = Layout(64, (("receipt", "128s"), ("sequence", "I")), "60x")
BUFFER = Layout(8, _words("addr size"))
TENSOR = Layout(64, (("buffer", "16s"), *_words("owner_task_id start_offset"), ("version", "i"), ("ndims", "B"),
                     ("dtype", "B"), ("manual_dep", "?"), ("is_contiguous", "?"), ("address_space", "B"),
                     ("", "3x"), ("shapes", "5I"), ("extent_elem_cache", "Q"), ("strides", "5I")), "36x")
DECODE_SAMPLE = Layout(8, (("device", "128s"), *_words(
    "host_begin_ns host_end_ns gather_ns upload_and_align_ns launch_to_readback_ns"
)))

LAYOUTS = {
    "SegmentPacket": SEGMENT, "LayerPacket": LAYER, "ResidentLayerPacket": RESIDENT_LAYER,
    "TargetPacket": TARGET, "CompactTargetPacket": COMPACT, "DecodeTargetPacket": DECODE,
    "TargetLayer": TARGET_LAYER, "Mesh": MESH, "VocabJoin": VOCAB_JOIN, "DraftArgs": DRAFT,
    "MarkovArgs": MARKOV, "DecodeReceipt": RECEIPT, "DispatchSlot": MAPPED_SLOT,
    "PTOBufferHandle": BUFFER, "Tensor": TENSOR, "HostDecodeSample": DECODE_SAMPLE,
}

SEGMENT_PACKER = SEGMENT.packer
TARGET_PACKER = Struct(SEGMENT_PACKER.format + "13Q")
DECODE_TAIL = Struct("<QQ")
TENSOR_BYTES = TENSOR.packer.size
HOST_SAMPLE_BYTES = DECODE_SAMPLE.packer.size
DECODE_VERSION = 6

ABI_SCHEMA = {
    "version": 1,
    "layouts": {name: layout.record() for name, layout in LAYOUTS.items()},
    "geometry": {"clusters": 32, "aic_per_cluster": 1, "aiv_per_cluster": 2, "batch": 64},
    "packet_versions": {"segment": 2, "target": 4, "compact": 5, "decode": DECODE_VERSION},
    "launch": {
        "launch_resident_cycle": "void(const SegmentPacket*, void*)",
        "launch_resident_dispatch": "void(const SegmentPacket*, void*, void*, uint32_t, int32_t)",
    },
    "exports": [
        "align_and_launch", "tensor_descriptor", "native_target_packet_version", "native_moe_replication",
        "native_mesh_partials", "create_stream", "destroy_stream", "synchronize_stream",
        "make_hc_notice", "reset_hc_notice", "free_hc_notice", "open_engram", "gather_engram", "prepare_decode",
    ],
}
