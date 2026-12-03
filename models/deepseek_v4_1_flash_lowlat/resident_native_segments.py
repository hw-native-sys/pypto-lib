# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Bind the resident rank tensors to the MK1, MK2 and Mesh packet ABIs."""

from dataclasses import dataclass
import ctypes as C
import struct
import time

import torch

from . import resident_native_moe
from .resident_native_abi import SEGMENT_PACKER, TENSOR_BYTES
from .resident_native_runtime import DTYPE, View, load_direct_resident

ROWS, WIDTH = 6, 5120
SOURCES = (2, 8, 14, 20, 24, 28, 32, 36)
TARGET = ((0, 1), (1, 2), (3, 8), (9, 14), (15, 20), (21, 24), (25, 28), (29, 32), (33, 36), (37, 40))


@dataclass(frozen=True)
class PacketRef:
    index: int


class Packets:
    """Place every generated descriptor and packet in the rank's own HBM."""

    def __init__(self, rank, lib, *, typed=False):
        self.rank = rank
        self.lib = lib
        self.typed = typed
        self.descriptors = {}
        self.packets = []
        self.lanes = []

    def add(self, fields):
        fields = tuple(fields)
        for field in fields:
            if isinstance(field, View):
                self.descriptors.setdefault(field, len(self.descriptors))
        handle = PacketRef(len(self.packets))
        self.packets.append(fields)
        return handle

    def bind_lanes(self, fields):
        fields = tuple(fields)
        for field in fields:
            if isinstance(field, View):
                self.descriptors.setdefault(field, len(self.descriptors))
        view = self.rank.alloc((96, 256), *DTYPE["INT64"])
        self.lanes.append((view, fields))
        return view

    def _copy(self, address, data):
        source = torch.frombuffer(bytearray(data), dtype=torch.uint8)
        self.rank.chip.copy_to(address, source.data_ptr(), len(data))

    def put(self, data):
        view = self.rank.alloc((len(data),), *DTYPE["UINT8"])
        self._copy(view.address, data)
        return view.address

    def _descriptor_bytes(self):
        count = len(self.descriptors)
        if self.typed:
            return b"".join(
                self.lib.tensor_descriptor(view.address, view.shape, view.dtype.value)
                for view in self.descriptors
            )
        storage = C.create_string_buffer(count * TENSOR_BYTES + 64)
        address = (C.addressof(storage) + 63) & ~63
        if self.lib.abi_tensor_size() != TENSOR_BYTES:
            raise RuntimeError("Unsupported native tensor ABI")
        for view, i in self.descriptors.items():
            shape = (C.c_uint32 * len(view.shape))(*view.shape)
            self.lib.fill_tensor_layout(address + i * TENSOR_BYTES, view.address, shape, len(view.shape), view.dtype.value)
        return C.string_at(address, count * TENSOR_BYTES)

    def seal(self):
        descriptor_base = self.put(self._descriptor_bytes())
        offsets = []
        total = 0
        for fields in self.packets:
            offsets.append(total)
            total += ((len(fields) * 8 + 63) // 64) * 64
        out = self.rank.alloc((total,), *DTYPE["UINT8"])
        payload = bytearray(total)
        def resolve(fields):
            values = []
            for field in fields:
                if isinstance(field, View):
                    values.append(descriptor_base + self.descriptors[field] * TENSOR_BYTES)
                elif isinstance(field, PacketRef):
                    values.append(out.address + offsets[field.index])
                else:
                    values.append(field)
            return values

        for offset, fields in zip(offsets, self.packets, strict=True):
            struct.pack_into(f"<{len(fields)}Q", payload, offset, *resolve(fields))
        self._copy(out.address, payload)
        for view, fields in self.lanes:
            words = resolve(fields)
            lane = struct.pack("<256Q", *words, *([0] * (256 - len(words))))
            self._copy(view.address, lane * 96)
        return [out.address + offset for offset in offsets]


def _named(persistent, prefix):
    matches = [value for name, value in persistent.items() if name.startswith(prefix)]
    if len(matches) != 1:
        raise ValueError(f"Expected one resident tensor starting with {prefix!r}")
    return matches[0]


class NativeSegments:
    receipt_words = 8
    layer_slots = 40

    def __init__(self, rank, library, weights, ranges, cycles=1):
        self.rank = rank
        self._direct_host = load_direct_resident(library)
        if self._direct_host is not None:
            self.lib = self._direct_host
            self._sync_stream = self.lib.synchronize_stream
            self._destroy_stream = self.lib.destroy_stream
        else:
            if library is None:
                raise ValueError("The legacy resident path requires a host library")
            self.lib = C.CDLL(str(library))
            self.acl = C.CDLL("libascendcl.so")
            self.lib.align_and_launch.argtypes = [C.c_int, C.c_void_p, C.c_void_p]
            self.lib.align_and_launch.restype = C.c_uint64
            self.lib.abi_tensor_size.restype = C.c_uint64
            self.lib.fill_tensor_layout.argtypes = [C.c_void_p, C.c_uint64, C.c_void_p, C.c_uint32, C.c_uint8]
            self.lib.fill_tensor_layout.restype = None
            self.acl.aclrtCreateStream.argtypes = [C.POINTER(C.c_void_p)]
            self.acl.aclrtSynchronizeStreamWithTimeout.argtypes = [C.c_void_p, C.c_int32]
            self.acl.aclrtDestroyStream.argtypes = [C.c_void_p]
            self.stream = C.c_void_p()
            self._sync_stream = self.acl.aclrtSynchronizeStreamWithTimeout
            self._destroy_stream = self.acl.aclrtDestroyStream
        self.packets = Packets(rank, self.lib, typed=self._direct_host is not None)
        self.receipts = {(bounds, cycle): rank.alloc((96, self.receipt_words), *DTYPE["INT64"])
                         for bounds in ranges for cycle in range(cycles)}
        self.swa_top = rank.upload(torch.full((ROWS, 512), -1, dtype=torch.int32)) if ranges[0][0] == 0 else None
        self.fault = rank.alloc((self.layer_slots, 2, 32), *DTYPE["INT32"])
        self.fault_zero = torch.zeros(self.fault.shape, dtype=torch.int32)
        self.work = self._workspace()
        # Keep separate HBM allocations per layer. Identical fixture panels
        # share their offline file mapping, but do not share a device cache key.
        self.weights = {int(layer): self._upload_weights(int(layer), tensors) for layer, tensors in weights.items()}
        self.entries = self._build_entries(ranges, cycles)
        if self._direct_host is not None:
            status, self.stream = self.lib.create_stream()
        else:
            status = self.acl.aclrtCreateStream(C.byref(self.stream))
        self._check(status, "create native segment stream")

    def _upload_weights(self, layer, tensors):
        return {name: self.rank.upload(value) for name, value in tensors.items()}

    def _build_entries(self, ranges, cycles):
        layer_packets = {bounds: self._segment(*bounds) for bounds in ranges}
        addresses = self.packets.seal()
        entries = {}
        for (bounds, cycle), receipt in self.receipts.items():
            packet = addresses[layer_packets[bounds].index]
            entries[bounds, cycle] = self.packets.put(SEGMENT_PACKER.pack(packet, receipt.address,
                                                                  2, bounds[1] - bounds[0]))
        return entries

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self._check(self._destroy_stream(self.stream), "destroy native segment stream")

    @staticmethod
    def _check(code, label):
        if code:
            raise RuntimeError(f"{label} failed with ACL code {code}")

    def _workspace(self):
        result = {}
        for dtype, entries in (
            ("FLOAT32", {"attn_x": (16, 4, WIDTH), "attn_pre": (ROWS, 4), "post": (ROWS, 4),
                         "comb": (ROWS, 16), "parts": (512, 32), "stream_sq": (ROWS, 20),
                         "attn_z": (ROWS, WIDTH), "attn_sq": (ROWS, 32), "win": (ROWS * 5 * 16, 512),
                         "ws": (ROWS * 5 * 16, 16), "sparse": (ROWS * 16 * 16, 512),
                         "ss": (ROWS * 16 * 16, 16), "wire": (ROWS, WIDTH // 2),
                         "weights": (ROWS, 8), "route_weights": (36, 16)}),
            ("BFLOAT16", {"norm": (16, WIDTH), "rawq": (16, 1280), "rawkv": (16, 512),
                          "qnorm": (16, 1280), "unrot": (16, 4096), "query": (16, 4096),
                          "attn_wire": (16, WIDTH)}),
            ("FP8E4M3FN", {"a": (16, WIDTH), "q": (16, 1280), "mdata": (1, 16, 4096), "odata": (16, 1024)}),
            ("UINT8", {"sa": (1, 2560), "sq": (1, 640), "mscale": (1, 1, 2048),
                       "oscale": (1, 512), "mk2_workspace": (2 * 1024 * 1024,)}),
            ("INT32", {"ids": (ROWS, 8), "experts": (1, 64), "counts": (1, 64),
                       "tokens": (36, 16), "reverse": (ROWS, 8)}),
            ("INT64", {"packets": (96, 256), "mk2_receipts": (96, 8)}),
        ):
            for name, shape in entries.items():
                result[name] = self.rank.alloc(shape, *DTYPE[dtype])
        return result

    def _hc(self, x, weight, scale, bias, pre, rows=ROWS, *, cached=False):
        w = self.work
        linear = self.packets.add((x, weight, w["parts"], rows, 16))
        stats = self.packets.add((x, w["stream_sq"], rows))
        eps = struct.unpack("<I", struct.pack("<f", 1e-6))[0]
        squares = w["cached_hc"] if cached else w["stream_sq"]
        coeff = self.packets.add((w["parts"], squares, scale, bias, pre, w["post"],
                                  w["comb"], rows, eps, 20, 32, 16))
        return self.packets.add((linear, stats, coeff))

    def _wire_slots(self, which, rows, draft):
        prefix = "d_" if draft else ""
        inbox = self.rank.windows[f"{prefix}{which}_rs"].address
        stride = rows * WIDTH * 2
        rank = self.rank.rank
        return tuple(View(inbox + (slot * 8 + rank) * stride, (rows, WIDTH), *DTYPE["BFLOAT16"])
                     for slot in range(2))

    def _mesh(self, which, layer, wire, residual, pre, out, z, squares, *, draft=False, unified=False):
        w, q, p = self.work, self.rank.windows, self.rank.persistent
        epoch = p["epoch_base"].at(5 if draft else 0).address
        rank, context = self.rank.rank, self.rank.context
        prefix = "d_" if draft else ""
        ub_mesh = unified and "ub_squares" in w
        rows = 5 if draft else ROWS
        if ub_mesh:
            squares = w["ub_squares"]
        fault_layer = layer + 40 if draft else layer
        inbox, signal = q[f"{prefix}{which}_rs"].address, q[f"{prefix}{which}_sig"].address
        send = self.packets.add((wire.address, inbox, signal, epoch, rank, 8, rows, 2, WIDTH // 2,
                                 layer, context, context, 2, 0))
        # The target shared-only W2 path uses a lane-private Tensor descriptor.
        # Regular O-B and W2 stores resolve the same slot directly from the epoch.
        slots = self._wire_slots(which, rows, draft) if ub_mesh and which == "m" and not draft else ()
        post = self.packets.add((wire.address, inbox, signal, residual.address, w["post"].address,
                                 w["comb"].address, epoch, out.address, pre.address, z.address, squares.address,
                                 rank, 8, rows, layer, self.fault.at(fault_layer).at(which == "m").address, 2, 0, *slots))
        return send, post

    def _carry_view(self, key, layer):
        return self.rank.persistent["carry_" + key].at(layer)

    def _attention_input(self, lid, x):
        return self.rank.persistent["engram_x"] if lid == 1 else x

    def _prepare_input(self, lid):
        return lid < 2

    def _layer(self, lid, *, draft=False, unified=False):
        q, p, w = self.rank.views, self.rank.persistent, self.work
        if draft:
            # The draft kernels carry five live rows in the same padded tiles.
            x, z, squares, pre = (w[f"draft_{key}"].at(lid) for key in ("x", "z", "squares", "pre"))
            x_next, z_next, sq_next, pre_next = (w[f"draft_{key}"].at(lid + 1) for key in ("x", "z", "squares", "pre"))
            active, cos, sin, slots, union = (w[name] for name in
                ("query_active", "query_cos", "query_sin", "query_slots", "draft_window"))
            key_positions, positions = w["draft_visibility"], w["draft_position"]
            top = self.swa_top
            kv = q["cmp"].at(0)
            cache = q["draft_cache"].at(lid)
            weights = self.weights[lid + 40]
            prefix = "draft_"
            rows = 5
            prepare = lid == 0
        else:
            x, z, squares, pre = (self._carry_view(key, lid) for key in ("x", "z", "squares", "pre"))
            x_next, z_next, sq_next, pre_next = (self._carry_view(key, lid + 1) for key in ("x", "z", "squares", "pre"))
            active = _named(p, "active_inline")
            cos = _named(p, "target_cos_inline").at(min(lid // 2, 1))
            sin = _named(p, "target_sin_inline").at(min(lid // 2, 1))
            slots = _named(p, "slots_inline").at(0 if unified else lid)
            union = _named(p, "window_inline").at(0 if unified else lid)
            key_positions = _named(p, "key_positions_inline")
            positions = _named(p, "positions_inline")
            top = self.swa_top if lid < 2 else _named(p, "top_bank_inline").at(
                max(i for i, owner in enumerate(SOURCES) if owner <= lid)
            )
            kv = q["cmp"].at(min(3, max(0, (lid - 2) // 6)) if lid < 20 else 3)
            cache = q["cache"].at(lid)
            weights = self.weights[lid]
            prefix = ""
            rows = ROWS
            x = self._attention_input(lid, x)
            prepare = self._prepare_input(lid)
        cache = View(cache.address, (256, 544), cache.dtype, cache.itemsize)
        # Bind the packet's dedicated wire views. Resident Mesh producers
        # resolve the current epoch slot from the Mesh packet on device.
        attn_wire, moe_wire = w["attn_wire"], w["wire"]

        def layer(name):
            return q[prefix + name].at(lid)

        setup = self.packets.add((x.address, pre.address, z.address, squares.address)) if prepare else 0
        hc0 = self._hc(x, layer("linear"), layer("gain"), layer("bias"), w["attn_pre"], rows, cached=unified and not prepare)
        sw_only = unified and (draft or lid < 2)
        sparse = w["empty_sparse"] if sw_only else w["sparse"]
        sparse_stats = w["empty_sparse_stats"] if sw_only else w["ss"]
        mk1 = self.packets.add((
            z, squares, layer("norm"), active, w["norm"], w["a"], w["sa"],
            weights["qa"], weights["sa"], weights["kv"], weights["skv"], w["rawq"], w["rawkv"],
            layer("qnorm"), w["qnorm"], w["q"], w["sq"], layer("qb"), layer("sb"), w["unrot"],
            layer("kvnorm"), cos, sin, slots, cache, w["query"],
            w["win"], w["ws"], sparse, sparse_stats, layer("sink"), w["mdata"], w["mscale"],
            layer("wa"), layer("swa_scale"), w["odata"], w["oscale"], layer("wb"), layer("swb"),
            attn_wire, union, key_positions, positions, kv, top,
            w["merge_scales"].address if unified and not draft and "merge_scales" in w else 0,
        ))
        send0, post0 = self._mesh("a", lid, attn_wire, x, w["attn_pre"], w["attn_x"], w["attn_z"], w["attn_sq"],
                                  draft=draft, unified=unified)
        hc1 = self._hc(w["attn_x"], layer("ffn_linear"), layer("ffn_coeff_scale"), layer("ffn_coeff_bias"), pre_next, rows, cached=unified)
        if unified:
            mk2 = resident_native_moe.bind(self.packets, w, q, layer, weights, active, rows, draft,
                                          self.rank.rank, self.split_w13,
                                          replica_factor=self.draft_replica_factor if draft else self.replica_factor,
                                          replica_map=w.get("target_replica_map") if not draft else None)
        else:
            mk2 = self.packets.add((
                w["attn_z"], w["attn_sq"], layer("ffn_norm"), active, q["ones"], layer("ffn_router"),
                layer("ffn_router_bias"), layer("ffn_shared_w1"), layer("ffn_shared_s1"), layer("ffn_shared_w3"),
                layer("ffn_shared_s3"), layer("ffn_shared_w2"), layer("ffn_shared_s2"),
                weights["w1"], layer("ffn_s1"), weights["w3"], layer("ffn_s3"), weights["w2"], layer("ffn_s2"),
                w["ids"], w["weights"], w["experts"], w["counts"], w["tokens"], w["route_weights"],
                w["reverse"], w["wire"], w["packets"], w["mk2_receipts"], w["mk2_workspace"], lid + (41 if draft else 1), self.rank.rank,
            ))
        send1, post1 = self._mesh("m", lid, moe_wire, w["attn_x"], pre_next, x_next, z_next, sq_next,
                                  draft=draft, unified=unified)
        packets = (mk1, mk2, hc0, hc1, send0, post0, send1, post1, setup)
        if not unified:
            return packets

        eps = struct.unpack("<I", struct.pack("<f", 1e-20))[0]
        out = (active, w["norm"], w["a"], w["sa"], rows, 1, eps)
        ffn_norm = self.packets.add((w["attn_z"], w["attn_sq"], layer("ffn_norm"), *out, 0))
        next_ready = lid < 2 if draft else lid < 39 and not self._prepare_input(lid + 1)
        # Target Source layers read the BF16 input for scoring and compression.
        skip_bf16 = draft or lid + 1 not in SOURCES
        next_norm = (
            self.packets.add((z_next, sq_next, q[prefix + "norm"].at(lid + 1), *out, int(skip_bf16)))
            if next_ready else 0
        )
        return (*packets, ffn_norm, next_norm)

    def _segment(self, begin, end):
        return self.packets.add(item for i in range(begin, end) for item in self._layer(i))

    def reset(self):
        self.rank.copy_to(self.fault, self.fault_zero)

    def enqueue(self, bounds, cycle=0):
        start = self.lib.align_and_launch(self.rank.device, self.entries[bounds, cycle], self.stream)
        if not start:
            raise RuntimeError("Native rank alignment failed")
        return start

    def synchronize(self):
        self._check(self._sync_stream(self.stream, 12000), "native segment completion")
        return time.monotonic_ns()

    def run(self, bounds, cycle=0):
        return self.enqueue(bounds, cycle), self.synchronize()

    def validate(self, bounds, cycle=0):
        error = torch.empty_like(self.fault_zero)
        self.rank.copy_from(self.fault, error)
        if bool(torch.any(error)):
            raise AssertionError(error.nonzero().tolist())
        stamp = torch.empty((96, 8), dtype=torch.int64)
        self.rank.copy_from(self.receipts[bounds, cycle], stamp)
        if not torch.equal(stamp[:, 2], torch.arange(1, 97)) or not bool(torch.all(stamp[:, 7] == bounds[1] - bounds[0])):
            raise AssertionError("Missing or incomplete native segment lanes")
        return {"native_device_ns": int(stamp[:, 1].max() - stamp[:, 0].min()),
                "mk1_ns": int(stamp[:, 3].max()), "mk2_ns": int(stamp[:, 4].max()),
                "mesh_ns": int(stamp[:, 5].max()), "hc_ns": int(stamp[:, 6].max())}
