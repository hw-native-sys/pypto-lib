# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Losslessly pack official FP4 routed experts for the native resident EP8 ABI."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
import json
from math import prod
from pathlib import Path

import torch

from .utils import _pack_resident_mk2_payload, pack_b_scales, pack_routed_panels, unpack_b_scales

WORLD = 8
WIDTH = 5120
INTERMEDIATE = 2304
PROJECTIONS = ("w1", "w3", "w2")


class Shards:
    """Read bounded tensor ranges from the audited safetensors manifest."""

    def __init__(self, root, manifest):
        self.root = root
        self.entries = manifest["tensors"]

    def get(self, name, shape, dtype):
        shard, offset, found_shape, found_dtype, size = self.entries[name]
        if tuple(found_shape) != shape or found_dtype != dtype or size != shape[0] * shape[1]:
            raise ValueError(f"Unexpected checkpoint format for {name}: {found_shape}, {found_dtype}")
        if Path(shard).name != shard:
            raise ValueError(f"Unexpected shard filename for {name}")
        with (self.root / shard).open("rb") as file:
            file.seek(offset)
            data = bytearray(file.read(size))
        if len(data) != size:
            raise ValueError(f"Short read for {name}")
        return torch.frombuffer(data, dtype=torch.uint8).reshape(shape)


def checkpoint_to_kn(source):
    """Convert packed K nibbles in [N,K/2] to packed N nibbles in [K,N/2]."""
    even, odd = source[0::2], source[1::2]
    result = torch.empty((source.shape[1] * 2, source.shape[0] // 2), dtype=torch.uint8)
    result[0::2] = ((even & 15) | ((odd & 15) << 4)).t()
    result[1::2] = ((even >> 4) | (odd & 240)).t()
    return result


def inverse_native(packed, inner, width, band):
    """Undo the native nibble deinterleave and the stock panel permutation."""
    restored = torch.empty((inner, width // 2), dtype=torch.uint8)
    for begin in range(0, width, band):
        for start in range(begin, begin + band, 256):
            panel = min(256, begin + band - start)
            left, right = start * inner // 2, (start + panel) * inner // 2
            encoded = packed[left:right].view(inner // 128, panel // 32, 8, 256)
            nibbles = torch.cat((encoded & 15, encoded >> 4), dim=-1)
            raw = nibbles.view(inner // 128, panel // 32, 8, 16, 16, 2)
            raw = raw.permute(0, 2, 3, 1, 4, 5).reshape(inner, panel // 2, 2)
            restored[:, start // 2:(start + panel) // 2] = raw[..., 0] | (raw[..., 1] << 4)
    return restored


def verify_roundtrip(raw, native, codes, scales, inner, width, band):
    restored = inverse_native(native, inner, width, band)
    even = (restored[0::2] & 15) | ((restored[1::2] & 15) << 4)
    odd = (restored[0::2] >> 4) | (restored[1::2] & 240)
    if not torch.equal(raw[0::2], even.t()) or not torch.equal(raw[1::2], odd.t()):
        raise ValueError("Native FP4 payload did not round-trip to the checkpoint bytes")
    if not torch.equal(codes, unpack_b_scales(scales).t()):
        raise ValueError("Native scale bytes did not round-trip to the checkpoint bytes")


def write_layer(job, root, output, manifest_path):
    rank, layer, draft = job
    shards = Shards(root, read_manifest(manifest_path))
    if draft:
        prefix, local = f"mtp.{layer}", 16
    else:
        prefix, local = f"layers.{layer}", 48
    rank_dir = output / f"rank-{rank}"
    rank_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{'draft' if draft else 'target'}-{layer:02}"
    descriptor = rank_dir / f"{stem}.json"
    binary = rank_dir / f"{stem}.bin"
    if descriptor.exists():
        record = json.loads(descriptor.read_text())
        if binary.stat().st_size != record["bytes"] or record["checkpoint_manifest_sha256"] != manifest_hash(manifest_path):
            raise ValueError(f"Cannot reuse stale weight artifact {binary}")
        if record["packing_version"] != 2 or record["rank"] != rank or record["layer"] != layer:
            raise ValueError(f"Unexpected packing receipt for {binary}")
        return record
    staging = rank_dir / f"{stem}.partial"
    # The native route packet assigns expert id e to rank e % WORLD,
    # and looks up the resident expert at e // WORLD.
    expert_ids = list(range(rank, local * WORLD, WORLD))
    fields = {}
    with staging.open("wb") as sink:
        for projection in PROJECTIONS:
            inner, width, band = (
                (INTERMEDIATE, WIDTH, WIDTH // WORLD) if projection == "w2"
                else (WIDTH, INTERMEDIATE, INTERMEDIATE)
            )
            name = projection
            offset = sink.tell()
            digests = {name: sha256(), f"s{projection[-1]}": sha256()}
            scales = []
            for expert in expert_ids:
                path = f"{prefix}.ffn.experts.{expert}.{projection}"
                raw = shards.get(path + ".weight", (width, inner // 2), "I8")
                codes = shards.get(path + ".scale", (width, inner // 32), "F8_E8M0")
                stock = pack_routed_panels(checkpoint_to_kn(raw), band)
                native = _pack_resident_mk2_payload(stock.unsqueeze(0), inner, width, band)[0]
                packed_scales = pack_b_scales(codes.t())
                verify_roundtrip(raw, native, codes, packed_scales, inner, width, band)
                payload = memoryview(native.numpy()).cast("B")
                digests[name].update(payload)
                sink.write(payload)
                scales.append(packed_scales)
            fields[name] = {"offset": offset, "shape": [local, inner * width // 2],
                            "dtype": "uint8", "sha256": digests[name].hexdigest()}
            key = f"s{projection[-1]}"
            offset = sink.tell()
            for scales_for_expert in scales:
                payload = memoryview(scales_for_expert.numpy()).cast("B")
                digests[key].update(payload)
                sink.write(payload)
            fields[key] = {"offset": offset, "shape": [local, inner // 32, width],
                           "dtype": "uint8", "sha256": digests[key].hexdigest()}
        size = sink.tell()
    record = {"rank": rank, "layer": layer, "scope": "draft" if draft else "target",
              "expert_ids": expert_ids, "packing_version": 2,
              "checkpoint_manifest_sha256": manifest_hash(manifest_path),
              "file": binary.name, "bytes": size, "fields": fields,
              "byte_exact_projections": local * len(PROJECTIONS)}
    staging.replace(binary)
    write_json(descriptor, record)
    print(stem, rank, size, record["byte_exact_projections"], flush=True)
    return record


def write_json(path, record):
    staging = path.with_suffix(".pending")
    staging.write_text(json.dumps(record, indent=2) + "\n")
    staging.replace(path)


_manifest_path = None
_manifest = None
_manifest_hash = None


def read_manifest(path):
    global _manifest_path, _manifest, _manifest_hash
    if _manifest_path != path:
        raw = path.read_bytes()
        _manifest, _manifest_hash = json.loads(raw), sha256(raw).hexdigest()
        _manifest_path = path
    return _manifest


def manifest_hash(path):
    read_manifest(path)
    return _manifest_hash


def map_routed_layer(output, rank, layer, *, draft=False, w2_carrier=None):
    """Map native expert tensors, preferring a verified 160-column W2 companion pack.

    When no override is given, look for the companion under `output/w2-160`.
    Leave W2 in its original 640-column layout when the companion is absent.
    """
    scope = "draft" if draft else "target"
    if not 0 <= rank < WORLD or not 0 <= layer < (3 if draft else 40):
        raise ValueError("Rank or layer is outside the EP8 checkpoint")
    directory = Path(output) / f"rank-{rank}"
    record = json.loads((directory / f"{scope}-{layer:02}.json").read_text())
    path = directory / f"{scope}-{layer:02}.bin"
    local = 16 if draft else 48
    if (
        record["packing_version"] != 2
        or record["rank"] != rank or record["layer"] != layer or record["scope"] != scope
        or record["expert_ids"] != list(range(rank, local * WORLD, WORLD))
        or record["file"] != path.name or path.stat().st_size != record["bytes"]
    ):
        raise ValueError(f"Unexpected native expert artifact {path}")
    carrier = Path(w2_carrier) if w2_carrier is not None else Path(output) / "w2-160"
    carrier_manifest = carrier / "manifest.json"
    wide = None
    if carrier.is_dir():
        entries = read_manifest(carrier_manifest)
        matches = [item for item in entries if (item["rank"], item["layer"], item["draft"]) == (rank, layer, draft)]
        wide = carrier / directory.name / path.name
        field = record["fields"]["w2"]
        if (len(matches) != 1 or matches[0]["source_sha256"] != field["sha256"]
                or matches[0]["bytes"] != prod(field["shape"]) or wide.stat().st_size != matches[0]["bytes"]):
            raise ValueError(f"Unexpected 160-column W2 carrier {wide}")
    data = torch.from_file(str(path), size=record["bytes"], dtype=torch.uint8)
    result = {}
    for name, field in record["fields"].items():
        shape = tuple(field["shape"])
        offset, count = field["offset"], prod(shape)
        if field["dtype"] != "uint8" or shape[0] != local or offset < 0 or offset + count > data.numel():
            raise ValueError(f"Invalid mapped view for {name} in {path}")
        if name == "w2" and wide is not None:
            result["w2_160"] = torch.from_file(str(wide), size=count, dtype=torch.uint8).view(shape)
        else:
            result[name] = data.narrow(0, offset, count).view(shape)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("checkpoint_manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--layers", type=int, default=40)
    parser.add_argument("--draft-layers", type=int, default=3)
    parser.add_argument("--ranks", type=int, default=WORLD)
    args = parser.parse_args()
    if not (1 <= args.ranks <= WORLD and 0 <= args.layers <= 40 and 0 <= args.draft_layers <= 3):
        parser.error("requested ranks or layers are outside the released checkpoint")
    jobs = [(rank, layer, draft) for draft, count in ((False, args.layers), (True, args.draft_layers))
            for layer in range(count) for rank in range(args.ranks)]
    if not jobs:
        parser.error("request at least one layer")
    torch.set_num_threads(1)
    read_manifest(args.checkpoint_manifest)
    args.output.mkdir(parents=True, exist_ok=True)
    worker = partial(write_layer, root=args.checkpoint, output=args.output, manifest_path=args.checkpoint_manifest)
    with ProcessPoolExecutor(max_workers=16) as pool:
        receipts = list(pool.map(worker, jobs))
    write_json(args.output / "routed-manifest.json", {"segments": receipts,
               "bytes": sum(item["bytes"] for item in receipts),
               "byte_exact_projections": sum(item["byte_exact_projections"] for item in receipts),
               "world": WORLD, "checkpoint_manifest_sha256": manifest_hash(args.checkpoint_manifest)})


if __name__ == "__main__":
    main()
