# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Bind a complete hard-MIX target launch to the DSpark resident rank."""

import ctypes as C
import os
from os import fsencode
import struct

import torch

from . import resident_native_draft as draft
from . import resident_native_moe as moe
from .resident_native_abi import DECODE_TAIL, DECODE_VERSION, HOST_SAMPLE_BYTES, TARGET_PACKER
from .resident_native_engram import BANK_BYTES, BANKS, PAYLOAD_BYTES, NativeEngram
from .resident_native_runtime import DTYPE, View
from .resident_native_segments import NativeSegments, ROWS, SOURCES, _named

EPS = struct.unpack("<I", struct.pack("<f", 1e-20))[0]
ENGRAM = (1, 14)
TARGET_RANGE = (0, 40)


def _pair(low, high):
    return low | high << 32


def target_layout(stock, *, host_engram=False):
    windows = []
    for name, rows, cols in (("source_fine", 8 * 8 * 6, 1024), ("source_coarse", 8 * 6, 4096),
                            ("source_fine_flags", 64, 32), ("source_coarse_flags", 8, 32),
                            ("native_markov", 40, 16), ("native_markov_flags", 40, 32)):
        windows.append({"name": name, "shape": (rows, cols), "dtype": "INT32", "size": rows * cols * 4})
    tensors = stock["tensors"]
    if host_engram:
        tensors = [name for name in tensors if name not in {"engram_table", "engram_scales"}]
    return {**stock, "tensors": tensors, "native_windows": windows}


class NativeTarget(NativeSegments):
    """Drive input preparation, 40 target layers and sampling in one grid."""

    receipt_words = 16
    decode_sample = struct.Struct("<QQ11iI13Q")
    layer_slots = 43

    def __init__(
        self, rank, library, weights, *, cycles=1, whole=True, lm_slabs=None, split_w13=False, host_engram=False,
        replica_factor=None, draft_replica_factor=1, routed_pack=None, w2_carrier=None,
        replica_policy=None, replica_map=None,
    ):
        """Bind the serving rank's placement before uploading any layer weights.

        A direct map is a CPU int32 tensor with one entry per Target expert.
        Each entry carries the primary and secondary ranks in bits 0 to 5
        and a one-based local weight slot in bits 6 and up. A zero slot marks
        a nonresident expert. All ranks must agree on the owner bits.
        A callable policy takes the rank ID and returns a map in this format.
        """
        if host_engram and not whole:
            raise ValueError("Host Engram requires a native target with the decode state pipeline")
        self.host_engram = host_engram
        self._host_table = None
        self._host_cycle = None
        self._prepared_decode = None
        self._host_engram_ready = False
        self._host_engram_in_flight = False
        cos, sin = (rank.views[name] for name in ("rope_cos", "rope_sin"))
        if (
            cos.shape != sin.shape or len(cos.shape) != 3
            or cos.shape[0] != 2 or cos.shape[1] < 1 or cos.shape[2] != 32
            or (cos.dtype, cos.itemsize) != DTYPE["FLOAT32"]
            or (sin.dtype, sin.itemsize) != DTYPE["FLOAT32"]
        ):
            raise ValueError("Native RoPE tables must be matching FP32 [2, positions, 32] tensors")
        self.rope_capacity = cos.shape[1]
        self.whole = whole
        self.lm_slabs = lm_slabs or {}
        self.split_w13 = split_w13
        has_override = replica_map is not None or replica_policy is not None
        if replica_map is not None and replica_policy is not None:
            raise ValueError("Pass either replica_policy or replica_map")
        if replica_factor is None:
            replica_factor = 2 if has_override else 1
        if replica_factor not in (1, 2) or draft_replica_factor not in (1, 8):
            raise ValueError("Native MoE supports Target replication 1 or 2 and Draft replication 1 or 8")
        if has_override and replica_factor != 2:
            raise ValueError("A Target replica override requires replica_factor=2")
        self.replica_factor = replica_factor
        self.draft_replica_factor = draft_replica_factor
        self.replicated = replica_factor != 1 or draft_replica_factor != 1
        if self.replicated and (not whole or rank.world != 8 or split_w13 or routed_pack is None):
            raise ValueError("Replicated MoE requires the whole EP8 cycle, a routed pack, and whole-expert W13")
        self.routed_pack, self.w2_carrier = routed_pack, w2_carrier
        self.target_experts, self.target_replica_map = (), None
        if replica_factor == 2:
            if replica_map is None:
                if replica_policy is None or isinstance(replica_policy, str):
                    from .resident_replica_policy import resolve_policy

                    replica_policy = resolve_policy(replica_policy)
                if not callable(replica_policy):
                    raise ValueError("replica_policy must be a policy name or a callable accepting the rank ID")
                replica_map = replica_policy(rank.rank)
            self.target_experts, self.target_replica_map = moe.validate_replica_map(rank.rank, replica_map)
        if split_w13:
            for layer in weights.values():
                w1, w3 = layer["w1"], layer["w3"]
                if (w1.shape != w3.shape or w1.ndim != 2 or not w1.shape[0] or w1.shape[0] % 2 != 0 or
                        w1.shape[1] != 5120 * 2304 // 2 or w1.dtype != torch.uint8 or w3.dtype != torch.uint8):
                    raise ValueError("Split W13 requires paired continuity and split uint8 weight banks")
        self.notice = 0
        self.notice_id = 0
        try:
            super().__init__(rank, library, weights, (TARGET_RANGE,), cycles)
        except BaseException:
            if self.notice:
                self.lib.free_hc_notice(self.notice, self.notice_id)
            raise

    def __exit__(self, *exc):
        self._prepared_decode = None
        if self._host_cycle:
            self.lib.close_host_cycle(self._host_cycle)
        super().__exit__(*exc)
        if self._host_table:
            self._host_table.close()
        self._check(self.lib.free_hc_notice(self.notice, self.notice_id), "release HC readiness counter")

    def _carry_view(self, key, layer):
        return super()._carry_view(key, layer % 2 if self.whole else layer)

    def _attention_input(self, lid, x):
        return self.rank.persistent["engram_x"] if lid in ENGRAM else x

    def _prepare_input(self, lid):
        return lid < 2 or lid == 14

    def _metadata(self, name):
        return _named(self.rank.persistent, name + "_inline")

    def _upload_weights(self, layer, tensors):
        experts = self.target_experts if layer < 40 else range(128) if self.draft_replica_factor == 8 else ()
        if not experts:
            return super()._upload_weights(layer, tensors)
        dense = {name: value for name, value in tensors.items() if name not in (*moe.ROUTED_FIELDS, "w2")}
        return (super()._upload_weights(layer, dense)
                | moe.upload_replicated_routed(self.rank, self.routed_pack, self.w2_carrier, layer, experts))

    def _workspace(self):
        packet_version = getattr(self.lib, "native_target_packet_version", None)
        if packet_version is None or packet_version() != 4:
            raise RuntimeError("Unsupported native target packet version")
        if self.replicated and getattr(self.lib, "native_moe_replication", None) is None:
            raise RuntimeError("The native device image does not support MoE replication")
        work = super()._workspace()
        work["merge_scales"] = self.rank.alloc((ROWS, 8, 32), *DTYPE["UINT8"])
        if self.target_replica_map is not None:
            work["target_replica_map"] = self.rank.upload(self.target_replica_map)
        if self.host_engram:
            work["host_engram_input"] = self.rank.alloc((BANKS, BANK_BYTES), *DTYPE["UINT8"])
            work["decode_receipt"] = self.rank.alloc((128,), *DTYPE["UINT8"])
            work["upload_flag"] = self.rank.alloc((64,), *DTYPE["UINT8"])
        for name, packed in self.lm_slabs.items():
            if name not in {"head_weight", "draft_head_weight"}:
                raise ValueError(f"Unsupported LM slab {name}")
            raw = self.rank.views[name]
            if packed.ndim != 1 or packed.numel() != raw.shape[0] * raw.shape[1] or packed.dtype != torch.bfloat16:
                raise ValueError(f"Invalid offline LM slab for {name}")
            work[name + "_slabs"] = self.rank.upload(packed)
        self.mesh_partials = self.lib.native_mesh_partials()
        if self.mesh_partials not in (32, 64):
            raise RuntimeError("Unsupported native Mesh partial count")
        if self.mesh_partials == 64:
            work["ub_squares"] = self.rank.alloc((6, 64), *DTYPE["FLOAT32"])
        work.update(moe.workspace(self.rank))
        for key, columns in (("empty_sparse", 512), ("empty_sparse_stats", 16)):
            work[key] = self.rank.upload(torch.zeros((6 * 16 * 8, columns), dtype=torch.float32))
        if self.whole:
            work.update(draft.workspace(self.rank))
        for kind, entries in (
            ("FLOAT32", {"source_proj": (16, 512), "source_gates": (16, 512),
                         "index_proj": (16, 128), "index_raw": (16, 4096), "index_weight": (16, 32),
                         "engram_local": (24, 16), "engram_xsq": (24, 16), "engram_gates": (24, 16),
                         "head_tiles": (16, 64), "head_local_scores": (6, 16), "head_scores": (6, 16),
                         "head_unused": (16, 128), "cached_hc": (6, self.mesh_partials)}),
            ("BFLOAT16", {"source_latent": (16, 512), "index_key": (16, 128), "head_hidden": (16, 5120)}),
            ("UINT8", {"index_query": (6, 2048), "index_scales": (6, 128), "index_scratch": (6, 2176),
                       "head_scale": (16, 160)}),
            ("INT32", {"index_plan": (6, 2064), "index_local": (6, 1024), "pool_local": (6, 4096),
                       "source_fault": (2, 32, 32), "engram_fault": (2, 32, 32), "engram_stats": (48,),
                       "head_fault": (32, 32), "head_ids": (16, 64), "head_local_ids": (6, 16), "head_pair": (16,), "hc_epoch": (16,)}),
        ):
            for name, shape in entries.items():
                work[name] = self.rank.alloc(shape, *DTYPE[kind])
        return work

    def _raw_mesh(self, inbox, flags, fault, epoch, phase):
        rank = self.rank
        return (rank.windows[inbox].address, rank.windows[flags].address, rank.context, fault.address,
                _pair(rank.rank, 8), _pair(epoch, phase))

    def _source(self, layer, mk1):
        q, w, p = self.rank.views, self.work, self.rank.persistent
        idx_owner = SOURCES.index(layer)
        kv_owner = min(idx_owner, 3)
        ratio, reindex = (2 if layer < 20 else 1), int(layer > 20)
        coarse = int(layer == 20)
        page = 64 if ratio == 2 else 128
        keys, pages = q["idx"].at(kv_owner), q["pages"].at(kv_owner)
        request = self._metadata("request")
        history, page_count = keys.shape[0] - 16, pages.shape[0]
        latent = w["source_latent"]
        qcos, qsin = (self._metadata("target_cos").at(1), self._metadata("target_sin").at(1))
        ccos, csin = (self._metadata("cmp_cos").at(kv_owner), self._metadata("cmp_sin").at(kv_owner))
        normalized, q_payload, q_scale = mk1[4], mk1[15], mk1[16]
        query_project = self.packets.add((q_payload, q_scale, q["idxq"].at(idx_owner), q["idxs"].at(idx_owner),
                                         w["index_raw"], 1280, 4096, 1, 1, 128, 0, 4096, 1))
        query_score = self.packets.add((normalized, q["idxw"].at(idx_owner), w["index_weight"], 5120, 32))
        pair = self.packets.add((normalized, q["cmpw"].at(kv_owner), q["cmpgate"].at(kv_owner),
                                 w["source_proj"], w["source_gates"], 5120, 512))
        project = self.packets.add((normalized, q["cmpw"].at(kv_owner), w["source_proj"], 5120, 512))
        index = self.packets.add((latent, q["index_key"].at(kv_owner), w["index_proj"], 512, 128))
        publish = self.packets.add((latent, w["index_key"], ccos, csin, request, q["cmp"].at(kv_owner),
                                    keys, 6, ratio, history))
        query = self.packets.add((w["index_raw"], qcos, qsin, w["index_query"], w["index_scales"], 6))
        plan = self.packets.add((self._metadata("pool"), request, pages, w["index_plan"], page, page_count, history))
        scan = self.packets.add((w["index_query"], w["index_scales"], w["index_weight"], keys, pages, request,
                                 w["index_plan"], w["index_scratch"], w["index_local"], w["pool_local"],
                                 self.rank.rank, page, page_count, history, ratio, 2, reindex, coarse, 6, 8))
        merge_fine = self.packets.add((w["index_local"], request, pages, mk1[44], 0, 0,
                                       6, 512, 8, page, page_count, history, ratio, 1))
        merge_coarse = self.packets.add((w["pool_local"], request, pages, self._metadata("pool"), 0, 0,
                                         6, 2048, 8, page, page_count, history, ratio, 0))
        fine = self._raw_mesh("source_fine", "source_fine_flags", w["source_fault"].at(0), idx_owner + 1, idx_owner)
        pool = self._raw_mesh("source_coarse", "source_coarse_flags", w["source_fault"].at(1), idx_owner + 1, 0)
        pointers = (w["source_proj"], w["source_gates"], q["cmpnorm"].at(kv_owner), request,
                    q["ring"].at(kv_owner), p["journal"].at(kv_owner), latent, w["index_proj"],
                    q["index_norm"].at(kv_owner), w["index_key"], w["index_local"], w["pool_local"])
        args = self.packets.add((*fine, *pool, pair, project, index, publish, query, plan, scan, merge_fine, merge_coarse,
                                 *(v.address for v in pointers), 0, _pair(6, ratio), _pair(reindex, coarse)))
        return args, query_project, query_score

    def _engram(self, lid):
        q, p, w = self.rank.views, self.rank.persistent, self.work
        bank = ENGRAM.index(lid)
        for name, shape in (
            ("e_value", (96, 640)), ("e_stats", (16, 48)),
            ("e_vsig", (32, 32)), ("e_ssig", (16, 32)),
        ):
            if self.rank.windows[name].shape != shape:
                raise ValueError(f"Invalid resident Engram window {name}")
        prefix = ("payload_inline11360", "scales_inline11361", "projected_inline11340",
                  "sq_inline11350") if bank == 0 else (
                  "payload_inline11426", "scales_inline11427", "projected_inline11406",
                  "sq_inline11416")
        payload, scales, projected, squares = (p[name] for name in prefix)
        rank, context = self.rank.rank, self.rank.context
        epoch = p["epoch_base"].at(2)
        x = self._carry_view("x", lid)
        original, updated = (View(v.address, (64, 5120), v.dtype, v.itemsize) for v in (x, p["engram_x"]))
        if self.host_engram:
            base = w["host_engram_input"].address + bank * BANK_BYTES
            payload = View(base, payload.shape, payload.dtype, payload.itemsize)
            scales = View(base + PAYLOAD_BYTES, scales.shape, scales.dtype, scales.itemsize)
            a = quant = 0
        else:
            a = self.packets.add((self._metadata("hashes").at(bank), q["engram_table"], q["engram_scales"]))
            quant = self.packets.add((0, 0, q["ones"], self._metadata("active"), payload, scales, 6144, 6144, 1, 0))
        proj = self.packets.add((payload, scales, q["engram_wkv"].at(bank), q["engram_codes"].at(bank),
                                 projected, 6144, 3200, 1, 0, 128, 0, 3200, 1))
        sq = self.packets.add((projected, squares))
        dot = self.packets.add((projected, original, q["engram_weight"].at(bank), squares,
                                w["engram_local"], w["engram_xsq"], rank))
        gate = self.packets.add((epoch, w["engram_xsq"], w["engram_local"], self.rank.windows["e_stats"],
                                 w["engram_gates"], context))
        value_window = self.rank.windows["e_value"]
        owned_value_slot = value_window.at((bank * 8 + rank) * 6).address
        apply = self.packets.add((epoch, original, w["engram_gates"], projected, self.rank.windows["e_value"],
                                  updated, 64, rank, context))
        mesh_v = self._raw_mesh("e_value", "e_vsig", w["engram_fault"].at(0), bank + 1, bank)
        mesh_s = self._raw_mesh("e_stats", "e_ssig", w["engram_fault"].at(1), bank + 1, bank)
        return self.packets.add((*mesh_v, *mesh_s, a, quant, proj, sq, dot, gate, apply,
                                 w["engram_local"].address, w["engram_stats"].address, bank, owned_value_slot))

    def _target_layer(self, lid):
        fields = self._layer(lid, unified=True)
        source = query = score = 0
        if lid in SOURCES:
            desc = self.packets.packets[fields[0].index]
            source, query, score = self._source(lid, desc)
        engram = self._engram(lid) if lid in ENGRAM else 0
        p = self.rank.persistent
        taps = self.work["native_taps"] if self.whole else p["taps"]
        tap = self.packets.add((taps.address + (lid - 36) * 5120 * 2,
                                self._metadata("request").address)) if 36 <= lid <= 38 else 0
        return (*fields, source, query, score, engram, tap)

    def _head(self):
        q, p, w = self.rank.views, self.rank.persistent, self.work
        weight = q["head_weight"]
        base = self.rank.rank * weight.shape[0]
        active = self._metadata("active")
        rms = self.packets.add((self._carry_view("x", 40), self._carry_view("pre", 40), q["head_norm"], active, w["head_hidden"],
                                w["head_unused"], w["head_scale"], 5120, 6, 1, 0, EPS))
        lm = self.packets.add((w["head_hidden"], weight, w["head_unused"], w["head_tiles"], w["head_ids"],
                               active, base, weight.shape[0], 6, 0))
        fold = self.packets.add((w["head_tiles"], w["head_ids"], active, w["head_local_scores"],
                                 w["head_local_ids"], base, 0))
        mesh = self._raw_mesh("pairs", "h_sig", w["head_fault"], 1, 0)
        return self.packets.add((*mesh, fold, w["head_local_scores"].address, w["head_local_ids"].address,
                                 w["head_pair"].address, w["head_scores"].address, p["sampled"].address,
                                 rms, lm, 0, _pair(6, 0)))

    def _build_entries(self, ranges, cycles):
        q, p = self.rank.views, self.rank.persistent
        if self._direct_host is not None:
            status, self.notice, notice_address, self.notice_id = self.lib.make_hc_notice()
        else:
            self.notice, self.notice_id = C.c_void_p(), C.c_uint32()
            address = C.c_uint64()
            self.lib.make_hc_notice.argtypes = [C.POINTER(C.c_void_p), C.POINTER(C.c_uint64), C.POINTER(C.c_uint32)]
            self.lib.reset_hc_notice.argtypes = [C.c_void_p, C.c_void_p]
            self.lib.free_hc_notice.argtypes = [C.c_void_p, C.c_uint32]
            status = self.lib.make_hc_notice(C.byref(self.notice), C.byref(address), C.byref(self.notice_id))
            notice_address = address.value
        self._check(status, "allocate HC readiness counter")
        metadata = tuple(self._metadata(key) for key in ("request", "ids", "positions", "active", "slots", "window",
                         "key_positions", "target_cos", "target_sin", "cmp_cos", "cmp_sin", "hashes"))
        for name, value in (("target_cos", 1), ("target_sin", 0), ("cmp_cos", 1), ("cmp_sin", 0)):
            view = self._metadata(name)
            self.rank.copy_to(view, torch.full(view.shape, value, dtype=torch.float32))
        prepare = self.packets.add((*(q[key] for key in ("state", "control", "pending_ids", "token_map", "multipliers",
                                                         "buckets", "rope_cos", "rope_sin")), *metadata, 6, self.rope_capacity))
        embed = self.packets.add((self._metadata("ids"), p["carry_x"].at(0), q["embedding"]))
        identity = self.packets.add((p["carry_pre"].at(0),))
        head = self._head()
        layers = self.packets.add(v for lid in range(40) for v in self._target_layer(lid))
        draft_args = draft.bind_draft(self, EPS) if self.whole else None
        state_updates = [draft.bind_accept(self, cycle) for cycle in range(cycles)] if self.whole else [(None, None)]
        offsets = self.packets.seal()
        entries = {}
        for cycle, (accept, commit) in enumerate(state_updates):
            receipt = self.receipts[TARGET_RANGE, cycle]
            slabs = self.work.get("head_weight_slabs")
            payload = TARGET_PACKER.pack(offsets[layers.index], receipt.address, 4, 40,
                                  offsets[prepare.index], offsets[embed.index], offsets[identity.index], offsets[head.index],
                                  q["epochs"].address, p["epoch_base"].address,
                                  offsets[accept.index] if accept else 0, offsets[draft_args.index] if draft_args else 0,
                                  offsets[commit.index] if commit else 0, notice_address,
                                  self.work["cached_hc"].address, self.work["hc_epoch"].address,
                                  slabs.address if slabs is not None else 0)
            entries[TARGET_RANGE, cycle] = self.packets.put(payload)
            if self.host_engram and cycle == 0:
                fast = bytearray(payload + DECODE_TAIL.pack(self.work["decode_receipt"].address,
                                                       self.work["upload_flag"].address))
                struct.pack_into("<I", fast, 16, DECODE_VERSION)
                self._decode_entry = self.packets.put(fast)
        return entries

    def bind_host_engram(self, checkpoint, manifest, hashing):
        """Bind the checkpoint's host-offloaded spans and released token hash metadata."""
        if not self.host_engram or self._host_table is not None:
            raise RuntimeError("Host Engram requires an unbound host-Engram target")
        if self._direct_host is not None:
            engram = NativeEngram(self.lib, checkpoint, manifest, hashing, typed=True)
            try:
                self._prepared_decode = self.lib.prepare_decode(
                    engram.handle, self.rank.device, self.rank.rank, self._decode_entry, self.stream,
                    self.work["host_engram_input"].address, self.work["decode_receipt"].address,
                    self.work["upload_flag"].address,
                )
            except BaseException:
                engram.close()
                raise
            self._host_table = engram
            return
        self._bind_legacy_engram(checkpoint, manifest, hashing)

    def _bind_legacy_engram(self, checkpoint, manifest, hashing):
        self.lib.open_host_cycle.argtypes = []
        self.lib.open_host_cycle.restype = C.c_void_p
        self.lib.close_host_cycle.argtypes = [C.c_void_p]
        self.lib.close_host_cycle.restype = None
        self.lib.stage_native_engram.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p, C.c_int,
                                                C.c_void_p, C.c_int, C.c_void_p]
        self.lib.run_native_decode_staged.argtypes = [
            C.c_void_p, C.c_void_p, C.c_int, C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p,
            C.c_int32, C.c_int32, C.c_int32, C.c_void_p, C.c_int, C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p,
            C.c_char_p, C.c_int, C.c_void_p,
        ]
        self._persistent_decode = getattr(self.lib, "run_native_decode_persistent", None)
        if self._persistent_decode is not None:
            self._persistent_decode.argtypes = self.lib.run_native_decode_staged.argtypes
            self._persistent_decode.restype = C.c_int
        engram = NativeEngram(self.lib, checkpoint, manifest, hashing)
        try:
            self._host_cycle = self.lib.open_host_cycle()
            if not self._host_cycle:
                raise RuntimeError("Could not allocate the pinned native cycle arena")
            if self._persistent_decode is not None:
                prepare = self.lib.prepare_native_dispatch
                prepare.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p, C.c_int]
                prepare.restype = C.c_int
                self._check(prepare(self._host_cycle, engram.handle, self.stream, self.rank.rank),
                            "prepare persistent decode")
        except BaseException:
            if self._host_cycle:
                self.lib.close_host_cycle(self._host_cycle)
                self._host_cycle = None
            engram.close()
            raise
        self._host_table = engram

    def stage_native_engram(self, tokens, prior):
        """Stage one verification tile using up to three preceding committed token IDs."""
        if not self._host_table or self._host_engram_in_flight:
            raise RuntimeError("Engram staging requires an idle, bound host-Engram target")
        self._host_engram_ready = False
        if self._prepared_decode is not None:
            status = self._prepared_decode.stage(tokens, prior)
        else:
            current = (C.c_int32 * len(tokens))(*tokens)
            history = (C.c_int32 * len(prior))(*prior)
            status = self.lib.stage_native_engram(
                self._host_cycle, self._host_table.handle, current, len(current), history, len(history),
                self.work["host_engram_input"].address,
            )
        self._check(status, "stage native checkpoint Engram")
        self._host_engram_ready = True

    def enqueue(self, bounds, cycle=0):
        if self.host_engram and not self._host_engram_ready:
            raise RuntimeError("Stage the checkpoint Engram rows before enqueueing the cycle")
        result = super().enqueue(bounds, cycle)
        if self.host_engram:
            self._host_engram_ready = False
            self._host_engram_in_flight = True
        return result

    def synchronize(self):
        result = super().synchronize()
        self._host_engram_in_flight = False
        return result

    def decode_to_eos(self, position, anchor, prior, budget, *, eos, shared_stage=None):
        """Run from a committed prefix and return emitted tokens and binary cycle receipts.

        Initialize the device request state with the supplied position and
        anchor and with zero pending drafts before calling this method.
        A shared stage file must come from create_shared_engram_stage and
        belong to this request's existing percounter launch barrier.
        """
        if not self._host_table or self._host_engram_in_flight or self._host_engram_ready:
            raise RuntimeError("Decode requires an idle host-Engram target without staged rows")
        if position < 0 or budget < 0 or len(prior) != min(position, 3):
            raise ValueError("Expected the final three committed tokens and a nonnegative decode budget")
        flag = self.work["upload_flag"]
        self.rank.copy_to(flag, torch.zeros(flag.shape, dtype=torch.uint8))
        stage_path = fsencode(shared_stage) if shared_stage is not None else None
        persistent = bool(stage_path and (
            self._prepared_decode is not None or self._persistent_decode is not None
        ))
        self._host_engram_in_flight = True
        if persistent:
            self._reset_shared_stage(stage_path)
        if self._prepared_decode is not None:
            status, tokens, trace = self._prepared_decode.run(position, anchor, eos, prior, budget, stage_path or None)
            self._check(status, "native decode to EOS")
        else:
            tokens, trace = self._run_legacy_decode(position, anchor, prior, budget, eos, stage_path, persistent, flag)
        self._host_engram_in_flight = False
        if trace:
            if persistent:
                self._check_communication_faults()
            else:
                self.validate_target(0)
        return tokens, trace

    def _reset_shared_stage(self, path):
        if self.rank.rank == 0:
            slot_bytes = 64 + BANKS * BANK_BYTES
            fd = os.open(path, os.O_RDWR | os.O_NOFOLLOW | os.O_CLOEXEC)
            try:
                if os.fstat(fd).st_size not in (slot_bytes, 2 * slot_bytes):
                    raise ValueError("Invalid shared Engram stage size")
                os.ftruncate(fd, 2 * slot_bytes)
                for offset in (0, slot_bytes):
                    if os.pwrite(fd, bytes(64), offset) != 64:
                        raise OSError("Could not reset the shared Engram slot")
            finally:
                os.close(fd)
        self.rank.chip.comm_barrier(self.rank.comm)

    def _run_legacy_decode(self, position, anchor, prior, budget, eos, path, persistent, flag):
        history = (C.c_int32 * len(prior))(*prior)
        tokens = (C.c_int32 * budget)()
        trace = (C.c_uint64 * (HOST_SAMPLE_BYTES // C.sizeof(C.c_uint64) * budget))()
        emitted, cycles = C.c_int(), C.c_int()
        decode = self._persistent_decode if persistent else self.lib.run_native_decode_staged
        self._check(decode(
            self._host_cycle, self._host_table.handle, self.rank.device, self._decode_entry, self.stream,
            self.work["host_engram_input"].address, self.work["decode_receipt"].address, position, anchor, eos,
            history, budget, tokens, C.byref(emitted), trace, C.byref(cycles),
            path, self.rank.rank, flag.address,
        ), "native decode to EOS")
        return tokens[:emitted.value], bytes(trace)[:HOST_SAMPLE_BYTES * cycles.value]

    def _communication_faults(self):
        names = ("source_fault", "engram_fault", "head_fault")
        if self.whole:
            names += ("main_fault", "markov_fault")
        return (self.work[name] for name in names)

    def reset(self):
        super().reset()
        self._check(self.lib.reset_hc_notice(self.notice, self.stream), "reset HC readiness counter")
        self._check(self._sync_stream(self.stream, 12000), "settle HC readiness reset")
        for view in self._communication_faults():
            self.rank.copy_to(view, torch.zeros(view.shape, dtype=torch.int32))

    def _check_communication_faults(self):
        for view in (self.fault, *self._communication_faults()):
            fault = torch.empty(view.shape, dtype=torch.int32)
            self.rank.copy_from(view, fault)
            if torch.any(fault):
                raise RuntimeError(f"Native Mesh failed at {fault.nonzero().tolist()}")

    def validate_target(self, cycle=0):
        self._check_communication_faults()
        view = self.receipts[TARGET_RANGE, cycle]
        stamp = torch.empty(view.shape, dtype=torch.int64)
        self.rank.copy_from(view, stamp)
        if not torch.equal(stamp[:, 2], torch.arange(1, 97)):
            raise RuntimeError("Missing lane in native target")
        fields = ("prepare", "target", "source", "engram", "taps", "target_lm", "accept", "draft", "draft_lm", "markov")
        critical = stamp[stamp[:, 1].argmax()]
        phases = {name + "_ns": int(critical[index]) for index, name in enumerate(fields, start=3)}
        wall = int(critical[1] - stamp[:, 0].min())
        context = int(critical[13])
        return {"wall_ns": wall, **phases, "device_bookkeeping_ns": wall - sum(phases.values()),
                "draft_context_ns": context, "draft_layers_ns": phases["draft_ns"] - context,
                "engram_overlap_lookup_ns": int(stamp[:, 14].max()),
                                "engram_overlap_projection_ns": int(stamp[:, 15].max()),
                "device_begin_ns": int(stamp[:, 0].min()), "device_end_ns": int(critical[1])}
