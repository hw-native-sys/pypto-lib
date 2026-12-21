# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Validate TP8 lowlat weight files and stream the two full Engram banks."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from functools import cached_property
import hashlib
import io
import json
import math
import mmap
import os
from pathlib import Path
import time
import warnings

import torch

from scripts.v41_dspark_eval import data_io

_TP = 8
_CHUNK = 256 << 20
_HEADER = {
    "format_version": 1, "tp_size": _TP, "weight_bank_size": 40, "draft_weight_bank_size": 3,
    "num_routed_experts": 384, "draft_routed_experts": 128,
}
_BANK = {
    "hc_attn_fn", "hc_attn_scale", "hc_attn_base", "attn_norm_weight", "q_norm_weight", "kv_norm_weight",
    "attn_sink", "hc_ffn_fn", "hc_ffn_scale", "hc_ffn_base", "ffn_norm_weight",
    "gate_weight", "correction_bias",
}
for _matrix in ("wq_a", "wq_b", "wkv", "wo_a", "wo_b", "shared_w1", "shared_w2", "shared_w3",
                "routed_w13", "routed_w2"):
    _BANK.update((_matrix, _matrix + "_scale"))
_REQUIRED = _BANK | {"draft_" + name for name in _BANK} | {
    "target_embedding_weight", "final_norm_weight", "lm_head_weight", "draft_embedding_weight",
    "draft_main_proj_weight", "draft_main_proj_scale", "draft_main_norm_weight", "markov_final_norm_weight",
    "markov_lm_head_weight", "markov_markov_w1", "markov_markov_w2", "markov_confidence_weight",
    "engram_wkv", "engram_wkv_scale", "engram_weight", "c2a_compressor_wkv", "c2a_compressor_wgate",
    "c1a_compressor_wkv", "compressor_norm_weight", "index_wk", "index_norm_weight", "index_wq_b",
    "index_wq_b_scale", "index_weights_proj",
}
_SHARED = {"draft_embedding_weight": "target_embedding_weight", "markov_lm_head_weight": "lm_head_weight"}


def weight_names() -> set[str]:
    """Return the fixed model inputs shared by all decode steps and context lengths."""
    return set(_REQUIRED)


class _EngramShard(io.RawIOBase):
    """Read layer 1 and layer 14 consecutively with each layer padded independently."""

    def __init__(self, files, spans, rank, shard_rows, width):
        super().__init__()
        self.position = 0
        self.layer_bytes = shard_rows * width
        first = rank * shard_rows
        self.layers = [
            (files[path], start + first * width, max(0, min(shard_rows, rows - first)) * width)
            for path, start, rows in spans
        ]
        self.size = self.layer_bytes * len(self.layers)

    def readable(self):
        return not self.closed

    def seekable(self):
        return not self.closed

    def tell(self):
        self._checkClosed()
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        self._checkClosed()
        origins = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}
        if whence not in origins or offset + origins[whence] < 0:
            raise ValueError("Invalid Engram stream position")
        self.position = offset + origins[whence]
        return self.position

    def readinto(self, buffer):
        self._checkClosed()
        if self.position >= self.size or not len(buffer):
            return 0
        layer, offset = divmod(self.position, self.layer_bytes)
        source, start, valid = self.layers[layer]
        with memoryview(buffer).cast("B") as dst:
            if offset < valid:
                # preadv keeps the read offsets independent across rank streams sharing a file.
                n = os.preadv(source.fileno(), [dst[:valid - offset]], start + offset)
                if not n:
                    raise EOFError("Truncated Engram checkpoint tensor")
            else:
                n = min(len(dst), self.layer_bytes - offset)
                dst[:n] = bytes(n)
        self.position += n
        return n


class WeightPack:
    """A validated rank-major pack for 40 target and three draft layers."""

    def __init__(self, directory: Path, checkpoint: Path, specs, *, layout="native"):
        directory = Path(directory).resolve()
        checkpoint = Path(checkpoint).resolve()
        raw = (directory / "manifest.json").read_bytes()
        manifest = json.loads(raw)
        digest = hashlib.sha256(raw)
        for key, value in _HEADER.items():
            if type(manifest.get(key)) is not int or manifest[key] != value:
                raise ValueError(f"Expected {key}={value} in the TP8 manifest")
        self.routed_layout = manifest.get("routed_layout", "native")
        if layout not in ("native", "nz") or self.routed_layout != layout:
            raise ValueError(f"Expected {layout} TP8 routed weights, found {self.routed_layout}. "
                             "Export the matching pack offline before preparing the program.")
        source = manifest.get("source_checkpoint")
        if not isinstance(source, str) or not source or (directory / source).resolve() != checkpoint:
            raise ValueError("Weight pack source_checkpoint differs from the requested checkpoint")
        self.checkpoint_bound = "checkpoint_identity" in manifest
        if self.checkpoint_bound and manifest["checkpoint_identity"] != data_io.checkpoint_identity(checkpoint):
            raise ValueError("The checkpoint has changed since the weights were exported")
        records = manifest.get("tensors", {})
        if not isinstance(records, dict) or any(not isinstance(entry, dict) for entry in records.values()):
            raise ValueError("Expected a mapping of tensor names to weight descriptions")
        self.names = set(records)
        if self.names != _REQUIRED:
            raise ValueError(f"Unexpected or missing TP8 weight names: {sorted(self.names ^ _REQUIRED)}")
        shapes = {spec.name: (tuple(spec.shape), spec.dtype) for spec in specs}
        if missing := self.names - shapes.keys():
            raise ValueError(f"No model inputs for {sorted(missing)}")
        self._bindings = {}
        self.aliases = {}
        for name, entry in records.items():
            shape, dtype = shapes[name]
            if not shape or shape[0] != _TP or entry.get("shape") != list(shape):
                raise ValueError(f"{name}: expected rank-major shape {shape}, got {entry.get('shape')}")
            nbytes = math.prod(shape) * dtype.itemsize
            if entry.get("dtype") != str(dtype).removeprefix("torch.") or entry.get("nbytes") != nbytes:
                raise ValueError(f"{name}: expected {dtype} and {nbytes} bytes")
            file = entry.get("file")
            if not isinstance(file, str) or not file or Path(file).name != file:
                raise ValueError(f"{name}: expected a relative file name")
            path = directory / file
            info = path.stat() if path.is_file() else None
            if info is None or info.st_size != nbytes:
                raise ValueError(f"{file}: missing or wrong file size, expected {nbytes} bytes")
            target = _SHARED.get(name)
            if target and file == records[target].get("file"):
                if shapes[target] != shapes[name]:
                    raise ValueError(f"Incompatible alias {name} -> {target}")
                self.aliases[name] = target
            else:
                self._bindings[name] = (path, shape, dtype)
                digest.update(f"{file}:{info.st_size}:{info.st_mtime_ns}\n".encode())
        paths = [binding[0] for binding in self._bindings.values()]
        if len(set(paths)) != len(paths):
            raise ValueError("Undeclared file alias in TP8 weights")
        self.identity = digest.hexdigest()
        self._spans = data_io._engram_checkpoint_spans(checkpoint)
        self._engram_files = list(dict.fromkeys(path for bank in self._spans.values() for path, _, _ in bank))
        self.files = paths + self._engram_files

    @cached_property
    def mapped(self) -> dict[str, torch.Tensor]:
        """Retain read-only MAP_SHARED storage across the runtime worker fork."""
        result = {}
        for name, (path, shape, dtype) in self._bindings.items():
            with path.open("rb") as file:
                storage = mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ)
            # torch.frombuffer retains the mapping. All runtime accesses are read-only.
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="The given buffer is not writable")
                result[name] = torch.frombuffer(storage, dtype=torch.uint8).view(dtype).reshape(shape)
        return result

    def tensor(self, name: str) -> torch.Tensor:
        return self.mapped[self.aliases.get(name, name)]

    def inherited_host_tensors(self):
        from pypto.runtime.distributed_runner import ReadOnlyHostTensor

        return tuple(ReadOnlyHostTensor(value) for value in self.mapped.values())

    def upload(self, worker, buffers) -> None:
        """Copy each TP shard directly to its device after registering the mappings at prepare time."""
        copies = [[] for _ in range(_TP)]
        for name, source in self.mapped.items():
            destination = buffers[name]
            if (tuple(destination.worker_ids) != tuple(range(_TP)) or len(destination.shards) != _TP
                    or tuple(destination.full_shape) != tuple(source.shape)):
                raise ValueError(f"{name}: incorrect destination ranks or shape")
            if destination.dtype != source.dtype:
                raise ValueError(f"{name}: incorrect destination dtype")
            for rank, shard in enumerate(destination.shards):
                if shard.nbytes != source[rank].nbytes:
                    raise ValueError(f"{name}: incorrect destination byte count on rank {rank}")
                base, offset = data_io._shard_base_and_offset(shard)
                copies[rank].append((name, base, offset, source[rank].data_ptr(), shard.nbytes))

        size = sum(tensor.nbytes for tensor in self.mapped.values())
        transfer = data_io.LOG.transfer("WEIGHTS", size, "TP8")

        def upload_rank(rank):
            for name, base, offset, src, nbytes in copies[rank]:
                for start in range(0, nbytes, _CHUNK):
                    length = min(_CHUNK, nbytes - start)
                    worker.copy_to(base, src + start, length, dst_offset=offset + start, worker_id=rank)
                    transfer.advance(length, f"TP8 R{rank} {name}")

        with ThreadPoolExecutor(max_workers=_TP) as pool:
            list(pool.map(upload_rank, range(_TP)))
        if transfer.done != size:
            raise ValueError("Incomplete TP8 upload")
        data_io.LOG.progress("WEIGHTS", transfer.done, size, "TP8",
                             elapsed_sec=time.perf_counter() - transfer.start_time, unit_bytes=True)

    @contextmanager
    def window_sources(self):
        """Bind model-declared host init keys, which use the singular 'engram_scale'."""
        shard_rows = (data_io.ENGRAM_TABLE_ROWS + _TP - 1) // _TP
        with ExitStack() as stack:
            files = {path: stack.enter_context(path.open("rb", buffering=0)) for path in self._engram_files}
            sources = {}
            for key, bank, width in (
                ("engram_payload", "engram_payload", data_io.ENGRAM_HEAD_DIM),
                ("engram_scale", "engram_scales", data_io.ENGRAM_SCALE_DIM),
            ):
                sources[key] = [
                    stack.enter_context(_EngramShard(files, self._spans[bank], rank, shard_rows, width))
                    for rank in range(_TP)
                ]
            yield sources
