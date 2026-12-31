# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Stage DSpark weights and convert the live native expert banks."""

from collections.abc import Callable, Mapping
from importlib.util import find_spec

import torch


def native_nz_kernels():
    """Use the Ascend Triton backend when the vLLM environment provides it."""
    if find_spec("triton") is None or find_spec("triton.backends.ascend") is None:
        return None
    import dspark_nz  # noqa: PLC0415

    return dspark_nz


def pack_transposed_expert_weight(native_nd: torch.Tensor) -> torch.Tensor:
    """Return the DSpark NZ bytes for an Ascend W8A8 [expert, input, output] view.

    The caller casts the native matrix to ND and splits any fused gate/up on
    its output dimension first. A strided slice and a standalone projection
    follow the same layout.
    """
    if native_nd.ndim != 3 or native_nd.dtype != torch.int8:
        raise ValueError("Expected a three-dimensional INT8 expert weight")
    experts, inputs, outputs = native_nd.shape
    if min(experts, inputs, outputs) <= 0 or inputs % 32 or outputs % 16:
        raise ValueError("Expert dimensions must contain whole 16 by 32 NZ tiles")
    # Only the W8A8 model directory provides this converter.
    from utils import pack_nz  # noqa: PLC0415

    return pack_nz(native_nd.transpose(1, 2)).reshape(-1).view(torch.uint8)


class V41NativeW13:
    """Pin each rank's live MXFP4 gate/up and down tensors for an A5 V4.1 decode graph.

    Format 50 stores [48, 160, 4608, 16] bytes per layer. The kernel
    reads one descriptor at the start of each 48-row segment and applies
    its own expert and K offsets. Device addresses never enter a cache.
    """

    RANKS = 8
    LAYERS = 40
    EXPERTS = 48
    INTERMEDIATE = 2304
    K_BYTES = 2560
    LAYER_BYTES = EXPERTS * K_BYTES * 2 * INTERMEDIATE
    W2_BYTES = EXPERTS * (INTERMEDIATE // 2) * (K_BYTES * 2)
    TABLE_SHAPE = (LAYERS * EXPERTS, 1, 128)

    def __init__(self, language_model, rank: int, local_rank: int) -> None:
        import torch_npu  # noqa: PLC0415

        self.language_model = language_model
        self.local_rank = local_rank
        if not 0 <= rank < self.RANKS or len(language_model.model.layers) != self.LAYERS:
            raise ValueError("Native W13 requires V4.1 with 40 layers and EP8")
        if torch.npu.current_device() != local_rank:
            raise ValueError("Native W13 must be bound on its owning device")

        self.owners = []
        self.down_owners = []
        addresses = set()
        start = rank * self.EXPERTS
        expected = torch.full((self.RANKS * self.EXPERTS,), -1, dtype=torch.int64, device="cpu")
        expected[start : start + self.EXPERTS] = torch.arange(self.EXPERTS, device="cpu")
        for index, layer in enumerate(language_model.model.layers):
            experts = layer.mlp.experts.routed_experts
            weight = experts.w13_weight
            pointer = weight.data_ptr()
            storage = weight.untyped_storage()
            if (
                weight.device.type != "npu" or weight.device.index != local_rank
                or weight.dtype != torch.uint8 or int(torch_npu.get_npu_format(weight)) != 50
                or tuple(weight.shape) != (self.EXPERTS, self.K_BYTES, 2 * self.INTERMEDIATE)
                or weight.stride() != (self.K_BYTES * 2 * self.INTERMEDIATE, 1, self.K_BYTES)
                or weight.storage_offset() != 0 or storage.nbytes() != self.LAYER_BYTES
                or storage.data_ptr() != pointer or not pointer or pointer % 32 or pointer in addresses
            ):
                raise ValueError(f"Incompatible native W13 storage at layer {index}")
            mapping = experts._expert_map.detach().cpu()
            if mapping.dtype not in (torch.int32, torch.int64) or not torch.equal(mapping, expected):
                raise ValueError(f"Incompatible native expert placement at layer {index}")
            self.owners.append((weight, pointer))
            addresses.add(pointer)
            down = experts.w2_weight
            ptr = down.data_ptr()
            store = down.untyped_storage()
            width = self.INTERMEDIATE // 2
            hidden = self.K_BYTES * 2
            if (
                down.device != weight.device or down.dtype != torch.uint8
                or int(torch_npu.get_npu_format(down)) != 50
                or tuple(down.shape) != (self.EXPERTS, width, hidden)
                or down.stride() != (width * hidden, 1, width)
                or down.storage_offset() != 0 or store.nbytes() != self.W2_BYTES
                or store.data_ptr() != ptr or not ptr or ptr % 32 or ptr in addresses
            ):
                raise ValueError(f"Incompatible native W2 at layer {index}: shape={down.shape}, "
                                 f"stride={down.stride()}, dtype={down.dtype}, "
                                 f"format={torch_npu.get_npu_format(down)}, bytes={store.nbytes()}")
            self.down_owners.append((down, ptr))
            addresses.add(ptr)

    def device_tables(self) -> dict[str, torch.Tensor]:
        device = self.owners[0][0].device
        return {f"routed_w{i}": self._table(i).to(device) for i in (1, 2, 3)}

    def _table(self, projection: int) -> torch.Tensor:
        # Up starts after one gate projection in the first physical K tile.
        offset = self.INTERMEDIATE * 16 if projection == 3 else 0
        tag = 0x4453504B57313300 + projection
        owners = self.down_owners if projection == 2 else self.owners
        nbytes = self.W2_BYTES if projection == 2 else self.LAYER_BYTES
        rows = [[ptr + offset, tag, nbytes, i] for i, (_, ptr) in enumerate(owners)]
        headers = torch.zeros((self.LAYERS, self.EXPERTS, 16), dtype=torch.int64, device="cpu")
        headers[:, 0, :4] = torch.tensor(rows, dtype=torch.int64, device="cpu")
        return headers.view(torch.uint8).reshape(self.TABLE_SHAPE)

    def verify(self) -> None:
        """Reject model reload, storage replacement or device migration before replay."""
        layers = self.language_model.model.layers
        if torch.npu.current_device() != self.local_rank or len(layers) != self.LAYERS:
            raise RuntimeError("Native W13 model or device changed")
        for index, (owner, address) in enumerate(self.owners):
            current = layers[index].mlp.experts.routed_experts.w13_weight
            if (
                current is not owner or current.data_ptr() != address or current.device.index != self.local_rank
                or current.untyped_storage().nbytes() != self.LAYER_BYTES
            ):
                raise RuntimeError(f"Native W13 owner changed at layer {index}")
            down, pointer = self.down_owners[index]
            if (layers[index].mlp.experts.routed_experts.w2_weight is not down
                    or down.data_ptr() != pointer or down.device.index != self.local_rank
                    or down.untyped_storage().nbytes() != self.W2_BYTES):
                raise RuntimeError(f"Native W2 owner changed at layer {index}")


def physical_byte_view(tensor: torch.Tensor, offset: int, length: int) -> torch.Tensor:
    """Borrow a bounded ND view; the caller must keep the owning tensor alive."""
    storage = tensor.untyped_storage()
    available = storage.nbytes() - (tensor.data_ptr() - storage.data_ptr())
    if offset < 0 or length <= 0 or offset + length > available:
        raise ValueError("Physical byte view exceeds the owning allocation")
    import torch_npu  # noqa: PLC0415

    pointer = tensor.data_ptr() + offset
    storage = torch_npu._C._construct_storage_from_data_pointer(pointer, tensor.device, length)
    metadata = {
        "data_ptr": pointer,
        "nbytes": length,
        "size": (length,),
        "stride": (1,),
        "dtype": torch.uint8,
        "device": tensor.device,
        "storage_offset": 0,
    }
    return torch_npu._C._construct_NPU_Tensor_From_Storage_And_Metadata(metadata, storage)


def allocate_packed_nz(source: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Allocate native NZ storage matching a contiguous physical checkpoint payload."""
    if source.device.type != "cpu" or not source.is_contiguous():
        raise ValueError("Packed NZ upload requires a contiguous CPU tensor")
    target = torch.ops.npu.empty_with_format(
        list(source.shape), dtype=source.dtype, device=device, acl_format=29
    )
    if target.untyped_storage().nbytes() != source.nbytes:
        raise ValueError("Packed checkpoint bytes do not match native NZ storage size")
    return target


def upload_packed_nz(source: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Upload physical bytes into native NZ storage without a second NZ packing.

    Bounded ND aliases transfer bytes without interpreting the NZ layout.
    This also avoids copy_memory_'s signed 32-bit element count for large
    expert stacks. Each synchronous copy retains the native NZ allocation.
    """
    target = allocate_packed_nz(source, device)
    raw = source.view(torch.uint8).reshape(-1)
    chunk_bytes = 256 << 20
    for offset in range(0, source.nbytes, chunk_bytes):
        length = min(chunk_bytes, source.nbytes - offset)
        physical_byte_view(target, offset, length).copy_(raw[offset : offset + length])
    return target


class PackedNZStager:
    """Pipeline large CPU-to-NPU copies with two reusable, bounded pinned buffers.

    Use on one worker stream. Finish each upload before exposing its result so
    the borrowed physical views, the allocation, and the host slabs stay live.
    """

    def __init__(self, device: torch.device, chunk_bytes: int) -> None:
        if chunk_bytes <= 0:
            raise ValueError("chunk_bytes must be positive")
        self.device = device
        self.chunk_bytes = chunk_bytes
        self.buffers = [torch.empty(chunk_bytes, dtype=torch.uint8, pin_memory=True) for _ in range(2)]
        self.events = [torch.npu.Event() for _ in self.buffers]

    def upload(self, source: torch.Tensor) -> torch.Tensor:
        if source.nbytes <= self.chunk_bytes:
            return upload_packed_nz(source, self.device)
        target = allocate_packed_nz(source, self.device)
        raw = source.view(torch.uint8).reshape(-1)
        stream = torch.npu.current_stream(self.device)
        try:
            for block, offset in enumerate(range(0, raw.numel(), self.chunk_bytes)):
                index = block % len(self.buffers)
                if block >= len(self.buffers):
                    self.events[index].synchronize()
                size = min(self.chunk_bytes, raw.numel() - offset)
                slab = self.buffers[index][:size]
                slab.copy_(raw[offset : offset + size])
                physical_byte_view(target, offset, size).copy_(slab, non_blocking=True)
                self.events[index].record(stream)
        finally:
            stream.synchronize()
        return target


class ResidentWeightBanks:
    """Retain this rank's immutable DSpark weights across the native prefill handoff.

    The caller supplies the NZ keys from compiler metadata and budgets only
    unused device memory after reserving native prefill workspace.
    """

    def __init__(
        self,
        tensors: Mapping[str, torch.Tensor],
        nz_keys: frozenset[str],
        device: torch.device,
        upload_nz: Callable[[torch.Tensor], torch.Tensor],
    ) -> None:
        if not nz_keys <= tensors.keys():
            raise ValueError("Unknown NZ weight bank")
        self.pending = dict(tensors)
        self.nz_keys = nz_keys
        self.device = device
        self.upload_nz = upload_nz
        self.resident: dict[str, torch.Tensor] = {}

    def load(self, budget_bytes: int | None = None) -> dict[str, torch.Tensor]:
        """Load missing weights up to the additional budget, or all if omitted."""
        if budget_bytes is not None and budget_bytes < 0:
            raise ValueError("Weight upload budget must be nonnegative")
        for key in sorted(self.pending, key=lambda key: self.pending[key].nbytes, reverse=True):
            tensor = self.pending[key]
            size = tensor.nbytes
            if budget_bytes is not None and size > budget_bytes:
                continue
            self.resident[key] = self.upload_nz(tensor) if key in self.nz_keys else tensor.to(self.device)
            del self.pending[key]
            if budget_bytes is not None:
                budget_bytes -= size
        return dict(self.resident)


def _write_layer(bank: torch.Tensor, index: int, raw: torch.Tensor) -> None:
    physical_byte_view(bank, index * raw.numel(), raw.numel()).copy_(raw)


def consume_native_expert_weights(
    down_weights: list[torch.Tensor], gate_up_weights: list[torch.Tensor], *, stage_on_host: bool = False
) -> dict[str, torch.Tensor]:
    """Consume owned, layer-ordered Ascend W8A8 shards after the last native prefill.

    Each source list must contain exactly the local experts for this EP rank in
    the decoder's order. Releasing these allocations progressively bounds peak
    HBM. The caller must synchronize native work, discard its model references,
    and retire the worker on failure. Native inference cannot resume afterwards.
    """
    import torch_npu  # noqa: PLC0415

    layers = len(down_weights)
    if not layers or len(gate_up_weights) != layers or down_weights[0].ndim != 3:
        raise ValueError("Expected one down and one fused gate/up weight for every layer")
    device = down_weights[0].device
    experts, intermediate, hidden = down_weights[0].shape
    if device.type != "npu" or min(experts, intermediate, hidden) <= 0 or hidden % 32 or intermediate % 32:
        raise ValueError("Expected tile-aligned INT8 expert projections on an NPU")
    for bank, shape in (
        (down_weights, (experts, intermediate, hidden)),
        (gate_up_weights, (experts, hidden, 2 * intermediate)),
    ):
        if any(
            t.device != device
            or t.dtype != torch.int8
            or t.shape != shape
            or int(torch_npu.get_npu_format(t)) != 29
            for t in bank
        ):
            raise ValueError("Native expert shapes, devices, or layouts differ")

    def allocate(rows: int, columns: int) -> torch.Tensor:
        result = torch.ops.npu.empty_with_format(
            [layers * experts, rows, columns], dtype=torch.int8, device=device, acl_format=29
        )
        if result.untyped_storage().nbytes() != result.numel():
            raise ValueError("Unexpected padding in native NZ allocation")
        return result

    nz = native_nz_kernels()

    def write_projection(source, target, width, offset=0):
        if (
            nz is not None
            and source.numel() <= 2**31 - 1
            and source.untyped_storage().nbytes() == source.numel()
            and not source.storage_offset()
            and source.is_contiguous()
        ):
            physical = physical_byte_view(source, 0, source.numel())
            nz.transpose_nz(physical, target, source.shape, width, offset)
        else:
            dense = torch_npu.npu_format_cast(source, 2)[:, :, offset : offset + width]
            target.copy_(pack_transposed_expert_weight(dense))

    def layer_bytes(bank, layer, size):
        return physical_byte_view(bank, layer * size, size)

    if stage_on_host:
        # Keep all fused native projections on the host while the three flat NZ
        # banks are allocated. Store physical bytes in original layer order.
        for index in range(layers):
            source = gate_up_weights[index]
            if (not source.is_contiguous() or source.storage_offset()
                    or source.untyped_storage().nbytes() != source.numel()):
                raise ValueError("Host staging requires compact native NZ expert weights")
            gate_up_weights[index] = physical_byte_view(source, 0, source.numel()).cpu()
            del source
        torch.npu.empty_cache()

    stream = torch.npu.current_stream(device)
    down = allocate(hidden, intermediate)
    for layer in reversed(range(layers)):
        source = down_weights.pop()
        write_projection(source, layer_bytes(down, layer, source.numel()), hidden)
        # The physical byte view borrows the source allocation until copy completion.
        stream.synchronize()
        del source
    torch.npu.empty_cache()

    gate = allocate(intermediate, hidden)
    up = allocate(intermediate, hidden) if stage_on_host else None
    up_parts = []
    for layer in reversed(range(layers)):
        source = gate_up_weights.pop()
        if stage_on_host:
            raw = source
            source = torch.ops.npu.empty_with_format(
                [experts, hidden, 2 * intermediate], dtype=torch.int8, device=device, acl_format=29
            )
            physical_byte_view(source, 0, raw.numel()).copy_(raw)
            del raw
        size = source.numel() // 2
        up_layer = torch.empty(size, dtype=torch.uint8, device=device) if up is None else layer_bytes(up, layer, size)
        write_projection(source, layer_bytes(gate, layer, size), intermediate)
        write_projection(source, up_layer, intermediate, intermediate)
        if up is None:
            up_parts.append(up_layer)
        stream.synchronize()
        del source, up_layer
    torch.npu.empty_cache()

    if up is None:
        up = allocate(intermediate, hidden)
        for layer in range(layers):
            raw = up_parts.pop()
            _write_layer(up, layer, raw.reshape(-1))
            stream.synchronize()
            del raw
    return {"routed_w1": gate, "routed_w2": down, "routed_w3": up}
