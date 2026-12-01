# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Map real checkpoint Engram tables through the resident native host library."""

import ctypes as C
from pathlib import Path

BANKS, ROWS, WIDTH, GROUP = 2, 16, 6144, 32
PAYLOAD_BYTES = ROWS * WIDTH
SCALE_BYTES = PAYLOAD_BYTES // GROUP
BANK_BYTES = PAYLOAD_BYTES + SCALE_BYTES


class _Table(C.Structure):
    _fields_ = [("file", C.c_char_p), ("weight", C.c_uint64), ("scales", C.c_uint64), ("rows", C.c_uint64)]


class NativeEngram:
    def __init__(self, lib, checkpoint, manifest, hashing, *, typed=False):
        tables = []
        for layer in (1, 14):
            prefix = f"layers.{layer}.engram.embed."
            weight, scales = (manifest[prefix + suffix] for suffix in ("weight", "scale"))
            rows = weight["shape"][0]
            if (list(weight["shape"]) != [rows, 256] or weight["dtype"] != "F8_E4M3"
                    or list(scales["shape"]) != [rows, 8] or scales["dtype"] != "F8_E8M0"
                    or weight["shard"] != scales["shard"]):
                raise ValueError(f"Incompatible checkpoint Engram table for layer {layer}")
            path = Path(checkpoint) / weight["shard"]
            tables.append((bytes(path), weight["offset"], scales["offset"], rows))
        fields = ((hashing.token_map, (129280,)), (hashing.multipliers, (2, 4)), (hashing.primes, (2, 24)))
        for tensor, shape in fields:
            if (tensor.shape != shape or str(tensor.dtype) != "torch.int64" or tensor.device.type != "cpu"
                    or not tensor.is_contiguous()):
                raise ValueError(f"Expected contiguous CPU int64 Engram metadata with shape {shape}")
        self.lib = lib
        self.typed = typed
        addresses = tuple(tensor.data_ptr() for tensor, _ in fields)
        if typed:
            self.handle = lib.open_engram(tables, *addresses, hashing.pad_id)
        else:
            lib.open_host_engram.argtypes = [C.POINTER(_Table), C.c_void_p, C.c_void_p, C.c_void_p, C.c_int64]
            lib.open_host_engram.restype = C.c_void_p
            lib.close_host_engram.argtypes = [C.c_void_p]
            lib.close_host_engram.restype = None
            lib.gather_host_engram.argtypes = [C.c_void_p, C.c_void_p, C.c_int, C.c_void_p, C.c_int, C.c_void_p, C.c_void_p]
            lib.gather_host_engram.restype = C.c_int
            self.handle = lib.open_host_engram(
                (_Table * BANKS)(*(_Table(*table) for table in tables)), *addresses, hashing.pad_id,
            )
        if not self.handle:
            raise RuntimeError("Could not initialize native checkpoint Engram tables")

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        if self.handle:
            if not self.typed:
                self.lib.close_host_engram(self.handle)
            self.handle = None

    def gather_into(self, tokens, prior, destination, hashes=None):
        if not self.handle:
            raise RuntimeError("Native checkpoint Engram tables are closed")
        if self.typed:
            err = self.lib.gather_engram(self.handle, tokens, prior, destination, hashes or 0)
        else:
            current = (C.c_int32 * len(tokens))(*tokens)
            history = (C.c_int32 * len(prior))(*prior)
            err = self.lib.gather_host_engram(self.handle, current, len(current), history, len(history), destination, hashes)
        if err:
            raise ValueError("Native Engram could not encode the requested rows")


def create_shared_engram_stage(path):
    """Create the file-backed staging slot for one synchronized EP8 request."""
    path = Path(path)
    with path.open("xb") as stream:
        stream.truncate(64 + BANKS * BANK_BYTES)
    return path
