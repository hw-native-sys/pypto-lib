# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Borrow live vLLM Engram tables and stage the much smaller projection weights."""

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.distributed as dist


def _registered_view(host, address, device):
    """Keep the owner alive separately. This storage never owns the UVA mapping."""
    import torch_npu

    storage = torch_npu._C._construct_storage_from_data_pointer(address, device, host.nbytes)
    metadata = {
        "size": host.shape, "stride": host.stride(), "nbytes": host.nbytes, "dtype": host.dtype,
        "data_ptr": address, "storage_offset": 0, "device": device, "npu_format": 2,
        "layout": torch.strided, "memory_format": torch.contiguous_format, "requires_grad": False,
    }
    view = torch_npu._C._construct_NPU_Tensor_From_Storage_And_Metadata(metadata, storage)
    if view.data_ptr() != address or view.nbytes != host.nbytes:
        raise RuntimeError("Invalid native Engram view")
    return view


@dataclass
class _Binding:
    name: str
    module: object
    field: str
    holder: object
    host: torch.Tensor
    pointers: torch.Tensor
    address: int
    view: torch.Tensor

    def __post_init__(self):
        self.host_address = self.host.data_ptr()
        self.pointer_table = self.pointers.data_ptr()

    def verify(self):
        if (
            getattr(self.module, self.field) is not self.holder or self.holder.tensor is not self.host
            or self.host.data_ptr() != self.host_address or self.holder.ptrs is not self.pointers
            or self.pointers.data_ptr() != self.pointer_table or self.view.data_ptr() != self.address
            or self.view.device.index != torch.npu.current_device()
        ):
            raise RuntimeError(f"Native Engram owner changed for {self.name}")


def _validate_mapping(host, pointers, shape, chunk_rows):
    if not host.is_contiguous() or host.device.type != "cpu" or tuple(host.shape) != shape:
        raise ValueError("Unexpected native Engram shape or storage")
    rows, width = shape
    if not pointers or not pointers[0] or pointers[0] % 32:
        raise ValueError("Invalid native Engram address")
    if pointers != [pointers[0] + row * width for row in range(0, rows, chunk_rows)]:
        raise ValueError("Noncontiguous native Engram device mapping")


def bind_native_tables(model, loader, kernel, device):
    from vllm_ascend.models.deepseek_v41.engram.embedding import AscendParallelEngramEmbedding
    from vllm_ascend.models.deepseek_v41.engram.npu import CHUNK_ROWS, SharedUvaBuffer

    bindings = {}
    for embed in model.modules():
        if not isinstance(embed, AscendParallelEngramEmbedding):
            continue
        layer = embed.checkpoint_layer_id
        if layer not in (1, 14):
            raise ValueError(f"Unexpected native Engram layer {layer}")
        for field, attr, label in (("weight", "_codes_uva", "payload"), ("scale", "_scales_uva", "scales")):
            name = "engram_" + label + ("_layer14" if layer == 14 else "")
            holder = getattr(embed, attr)
            if name in bindings or not isinstance(holder, SharedUvaBuffer) or holder.tensor is None:
                raise ValueError(f"Expected exactly one live shared mapping for {name}")
            host = holder.tensor.view(torch.uint8)
            path, offset, shape, _ = loader.store.tensor_span(f"layers.{layer}.engram.embed.{field}")
            if tuple(shape) != tuple(kernel.info[name].shape) or holder.ptrs.device != device:
                raise ValueError(f"Incompatible native Engram mapping for {name}")
            pointers = holder.ptrs.cpu().tolist()
            _validate_mapping(host, pointers, tuple(shape), CHUNK_ROWS)
            rows, width = shape
            with Path(path).open("rb") as original:
                for row in (0, CHUNK_ROWS - 1, CHUNK_ROWS, rows - 1):
                    original.seek(offset + row * width)
                    if original.read(width) != bytes(host[row].tolist()):
                        raise ValueError(f"Checkpoint mismatch for {name} at row {row}")
            view = _registered_view(host, pointers[0], device)
            bindings[name] = _Binding(name, embed, attr, holder, holder.tensor, holder.ptrs, pointers[0], view)
    if len(bindings) != 4 or not bindings.keys() <= kernel.inputs:
        raise ValueError("V4.1 requires payload and scale mappings for layers 1 and 14")
    return bindings


def stage_projections(kernel, checkpoint, topology, group, device):
    from dspark_kernel import rank_local_stage
    from pypto.ir.param_info import _to_torch_dtype
    from pypto_serving.model.deepseek_v41.metadata import HostEngramResources
    from pypto_serving.model.tokenizer import load_tokenizer

    rank = dist.get_rank(group)
    with rank_local_stage(group, "read Engram projection weights"):
        if rank == 0:
            adapter = load_tokenizer(str(checkpoint))
            tokenizer = getattr(adapter, "tokenizer", adapter)
            rows = max(kernel.info[name].shape[0] for name in ("engram_payload", "engram_payload_layer14"))
            compiled_rows = (rows + topology.world - 1) // topology.world * topology.world
            source = HostEngramResources(checkpoint, topology, getattr(tokenizer, "_tokenizer", tokenizer),
                                         compiled_rows=compiled_rows)

    # Only rank zero constructs the replicated host resources. Broadcast the
    # local projection once as bytes, avoiding arithmetic on packed scales.
    values = {}
    for field in ("wkv", "wkv_scale", "weight", "token_map", "multipliers", "primes", "offsets"):
        name = "engram_" + field
        with rank_local_stage(group, f"prepare {name}"):
            info = kernel.info[name]
            dtype = _to_torch_dtype(info.dtype)
            if rank == 0:
                host = getattr(source, field)
                if field in ("wkv", "wkv_scale", "weight"):
                    host = host[0]
                if host.dtype != dtype or tuple(host.shape) != tuple(info.shape) or not host.is_contiguous():
                    raise ValueError(f"Incompatible checkpoint field {name}")
            else:
                host = torch.empty(tuple(info.shape), device="cpu", dtype=dtype)
            raw = host.view(torch.uint8)
        dist.broadcast(raw, src=dist.get_global_rank(group, 0), group=group)
        with rank_local_stage(group, f"stage {name}"):
            values[name] = raw.to(device).view(dtype)
    return values
