# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Resolve the emitted PyPTO host ABI on CPU using symbolic storage names."""

import importlib.util
import json
from dataclasses import dataclass, replace
from math import prod
from types import SimpleNamespace

from ..config import BLOCK_SIZE, FLASH

# Simpler type tag and size in bytes. The packed bytes for routed weights
# remain uint8 here. Their interpretation lives in the CCEC entry.
DTYPES = {
    "bfloat16": (6, 2),
    "int32": (2, 4),
    "int64": (7, 8),
    "uint8": (5, 1),
    "fp32": (0, 4),
    "fp8e4m3fn": (12, 1),
    "fp8e8m0": (13, 1),
}
TIED_WEIGHTS = {
    "draft_embedding_weight": "target_embedding_weight",
    "markov_lm_head_weight": "lm_head_weight",
}
ENGRAM_STRIDE = 48_000_000
ENGRAM = {"e0", "s0", "e1", "s1"}
RANKS = 8
STEPS = 8
VERIFY_ROWS = 8
DEFAULT_CAPACITY = 132000


def context_axes(capacity):
    """Return rank-local dynamic axes shared by the target and draft."""
    if not 0 < capacity <= FLASH.max_position_embeddings:
        raise ValueError(f"sequence capacity must be in [1, {FLASH.max_position_embeddings}]")
    pages = (capacity + BLOCK_SIZE - 1) // BLOCK_SIZE
    # One 64-row unit per C2A source and two per C1A source per logical page.
    units = sum(2 // FLASH.compress_ratios[layer] for layer in FLASH.kv_source_layer_ids)
    return {
        "freqs_cos": (-2, capacity),
        "freqs_sin": (-2, capacity),
        "draft_cos": (-2, capacity),
        "draft_sin": (-2, capacity),
        "target_c2a_table": (-1, pages),
        "target_c1a_table": (-1, pages),
        "c2a_index_block_table": (-1, pages),
        "c1a_index_block_table": (-1, pages),
        "compressed_cache_pool": (0, units * pages),
        "index_cache_pool": (0, units * pages),
        "index_cache_scale_pool": (0, units * pages),
    }


@dataclass(frozen=True)
class View:
    name: str
    shape: tuple
    dtype: str
    action: str
    storage: str = "-"
    offset: int = 0
    stride: int = 0

    def __getitem__(self, subscript):
        rank, *intervals = subscript
        if not 0 <= rank < RANKS or any(
            item != slice(0, size) for item, size in zip(intervals, self.shape[1:], strict=True)
        ):
            raise ValueError(f"unexpected TP slice for {self.name}")
        return replace(self, shape=self.shape[1:], offset=self.offset + rank * self.stride)

    def line(self):
        dtype, size = DTYPES[self.dtype]
        values = [
            self.action,
            self.name,
            self.storage,
            self.offset,
            prod(self.shape) * size,
            dtype,
            len(self.shape),
            *self.shape,
        ]
        return " ".join(map(str, values))


class Call:
    def __init__(self):
        self.tensors = []
        self.scalars = []

    def add_tensor(self, value, tag):
        if value is not None:
            self.tensors.append(value)

    def add_scalar(self, value):
        self.scalars.append(value)


@dataclass
class Window:
    name: str
    offset: int
    capacity: int

    def tensor(self, shapes, dtype):
        shape = tuple(shapes)
        label = dtype.name.lower().replace("float32", "fp32")
        if prod(shape) * DTYPES[label][1] > self.capacity:
            raise ValueError(f"TP window overflow for {self.name}")
        return View(self.name, tuple(shape), label, "window", offset=self.offset)


class Domain(list):
    def device_context(self, rank):
        return self[rank].device_ctx


def _view(parameter, shapes):
    name = parameter["name"].split("__ssa_")[0]
    shape = shapes[name]
    if shape[0] != RANKS or any(
        isinstance(d, int) and d not in (-1, n) for d, n in zip(parameter["shape"], shape, strict=True)
    ):
        raise ValueError(f"invalid TP8 shape {shape} for {name}")
    dtype = parameter["dtype"]
    size = DTYPES[dtype][1]
    stride = prod(shape[1:]) * size
    mode = {"In": "input", "InOut": "state", "Out": "output"}[parameter["direction"]]
    storage = "-" if mode == "output" else TIED_WEIGHTS.get(name, name)
    if name in ENGRAM:
        # Neighboring ranks overlap by the tail of their last hash table.
        stride = ENGRAM_STRIDE * shape[-1] * size
    # Read the same contiguous rank-major embedding bank on every
    # device. The two input views share a single HBM allocation.
    if storage in ("hash_params", "target_embedding_weight"):
        stride = 0
    return View(name, shape, dtype, mode, storage, stride=stride)


def rank_layout(step, specs):
    params = json.loads((step / "distributed_meta.json").read_text())["params"]
    shapes = {s.name: tuple(s.shape) for s in specs}
    fields = {p["name"]: _view(p, shapes) for p in params}
    fields["__comm_d0_ord"] = [None] * RANKS
    emitted = importlib.util.spec_from_file_location("decode_host", step / "orchestration/host_orch.py")
    module = importlib.util.module_from_spec(emitted)
    emitted.loader.exec_module(module)
    records = {}
    window_bytes = 0

    def domain(name, members, window_size, buffers, retain_after_run, **kwargs):
        nonlocal window_bytes
        if name != "comm_d0" or list(members) != list(range(RANKS)) or not retain_after_run or window_bytes:
            raise ValueError("expected one persistent TP8 domain")
        windows = {}
        for buf in buffers:
            windows[buf.name] = Window(buf.name, window_bytes, buf.nbytes)
            window_bytes += buf.nbytes
        if window_bytes != window_size:
            raise ValueError("unexpected communication window alignment")
        return Domain(SimpleNamespace(device_ctx="window", buffers=windows) for _ in members)

    def append(args, worker, tensor, tag, callables, name, index):
        if index != len(args.tensors):
            raise ValueError("rank tensor order changed")
        args.add_tensor(tensor, tag)

    def submit(orch, func, args, config, rank):
        if rank in records or args.scalars[0] != rank or set(args.scalars[1:]) != {"window"}:
            raise ValueError("unexpected distributed call")
        records[rank] = args

    module.TaskArgs = Call
    module.add_chip_tensor_arg = append
    module.make_tensor_arg = lambda value, tag: None
    module._submit_chip = submit
    module.prepare_rank_column = lambda *args, **kwargs: None
    module.decode_fwd_lowlat(
        SimpleNamespace(_worker=None, get_or_allocate_domain=domain),
        None,
        None,
        tensors=fields,
        callables={"decode_fwd_rank": 0},
        sub_ids=None,
        _keep=[],
        world_size=RANKS,
    )
    if len(records) != RANKS:
        raise ValueError("incomplete TP8 graph")
    # The vote buffer precedes the final page containing release counters.
    signal = ((window_bytes + 4095) & ~4095) + 64 * 18432 + 4096
    contexts = len(records[0].scalars) - 1
    for rank, call in records.items():
        header = [RANKS, len(call.tensors), contexts, signal + 4096, 1, STEPS]
        lines = [" ".join(map(str, header)), *(arg.line() for arg in call.tensors)]
        (step.parent / f"rank{rank}.layout").write_text("\n".join(lines) + "\n")
    return signal, contexts
