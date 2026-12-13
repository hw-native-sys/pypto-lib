# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: devices=2
# ci: no-sim
"""DeepSeek-V4.1 fused shared and routed experts with distributed transport."""

import argparse
import hashlib
import os
from functools import lru_cache
from pathlib import Path

import torch
import pypto.language as pl
import pypto.language.distributed as pld
from pypto.ir import DistributedConfig


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-p", "--platform", dest="backend_type", choices=["a5"], default="a5")
    parser.add_argument("--sim", dest="execution_mode", action="store_true")
    parser.add_argument("-d", "--device", type=str, default=None)
    parser.add_argument("--ep", type=int, choices=[2, 4, 8], default=2)
    parser.add_argument("--experts-per-rank", type=int, default=4)
    parser.add_argument("--case", choices=["all", "bounds", "tails", "zero", "full", "balanced", "shared"], default="all")
    parser.add_argument("--compile-only", action="store_true", default=False)
    parser.add_argument("--runtime-dir", type=str, default=None)
    parser.add_argument("--enable-chip-swimlane", type=int, nargs="?", const=1, default=0, choices=range(5))
    parser.add_argument("--dump-passes", action="store_true", default=False)
    parser.add_argument("--save-data", action="store_true", default=False)
    parser.add_argument("--golden-data", type=str, default=None)
    args = parser.parse_args()
    import config

    test_experts = args.ep * args.experts_per_rank
    if args.experts_per_rank <= 0 or not config.FLASH.num_experts_per_tok <= test_experts <= 384:
        parser.error("--experts-per-rank must give between TopK and 384 total routed experts")
    device_ids = list(range(args.ep)) if args.device is None else [int(value) for value in args.device.split(",")]
    if len(device_ids) != args.ep or len(set(device_ids)) != args.ep:
        parser.error("--device must name one distinct device per EP rank")


from config import FLASH as M
from config import EP_SIZE as EP_WORLD_SIZE, MOE_RECV_MAX as RECV_MAX
from config import MOE_TOKENS


N_LOCAL_EXPERTS = args.experts_per_rank if __name__ == "__main__" else M.n_routed_experts // EP_WORLD_SIZE
D = M.hidden_size
TOPK = M.num_experts_per_tok
MOE_INTER = M.moe_intermediate_size
MX_GROUP = M.weight_block_size[0]
K_SCALE = D // MX_GROUP
H_SCALE = MOE_INTER // MX_GROUP
SWIGLU_LIMIT = M.swiglu_limit


# Packed routed-weight layout.
MX_K_TILE = 256
MX_MM_INTER_TILE = 256
MX_W2_D_OUT_TILE = 256
MX_PACKED_LANE_ROWS = MX_K_TILE // 2
MX_PACKED_LANE_COLS = MX_MM_INTER_TILE // 2
MX_W1_PACKED_ROWS = (2 * (D // MX_K_TILE) * (MOE_INTER // MX_MM_INTER_TILE)) * MX_PACKED_LANE_ROWS
MX_W3_PACKED_ROWS = (2 * (D // MX_K_TILE) * (MOE_INTER // MX_MM_INTER_TILE)) * MX_PACKED_LANE_ROWS
MX_W2_PACKED_ROWS = (2 * (MOE_INTER // MX_K_TILE) * (D // MX_W2_D_OUT_TILE)) * MX_PACKED_LANE_ROWS
FP4_PANEL_ROWS = 256


def prepare_routed_scale(value):
    """Compensate the fused kernel's FP4/64 expansion in E8M0 exponent space."""
    codes = value.contiguous().view(torch.uint8)
    if not ((codes <= 248) | (codes == 255)).all().item():
        raise ValueError("MegaMoE routed weight scale exponent must be 0..248 or 255")
    return torch.where(codes == 255, codes, codes + 6).view(value.dtype)


def pack_checkpoint_zn(weight):
    """Pack checkpoint [..., N, K/2] nibble pairs as [..., K/32, N, 16]."""
    return weight.view(torch.uint8).unflatten(-1, (-1, 16)).transpose(-3, -2).contiguous()


def _resident_weight(tensors, name, projection, local_experts, upload_shape, *, sparse_zero=None):
    from quant import pack_fp8_nz, unpack_mx_b_scale

    value = tensors[name]
    # ZN reordering preserves all-zero FP4 bytes. Use the regular conversion
    # for replayed inputs, which have their own storage.
    if sparse_zero is not None and sparse_zero.owns(value):
        return value.view(upload_shape)
    k, n = (MOE_INTER, D) if projection.startswith(("routed_w2", "shared_w2")) else (D, MOE_INTER)
    if projection.startswith("shared_"):
        panel_cols = 256 if projection.startswith("shared_w2") else 128
        nz = pack_fp8_nz(value.reshape(-1, k, n))
        nz = nz.reshape(-1, n // panel_cols, panel_cols // 32, k // 256, 16, 16, 32)
        return nz.permute(0, 1, 3, 2, 4, 5, 6).contiguous().reshape(upload_shape)
    if projection.endswith("_scale"):
        panel_cols = 256 if projection.startswith("routed_w2") else 128
        logical = unpack_mx_b_scale(value.reshape(-1, local_experts * (k // MX_GROUP), n))
        scaled = prepare_routed_scale(logical.reshape(-1, k // MX_GROUP, n))
        blocks = scaled.reshape(-1, k // 64, 2, n // panel_cols, panel_cols // 16, 16).permute(0, 3, 1, 4, 5, 2)
        chunks = [
            chunk.permute(0, 1, 3, 2, 4, 5).reshape(blocks.shape[0], n // panel_cols, -1)
            for chunk in torch.split(blocks, 32, dim=2)
        ]
        return torch.cat(chunks, dim=-1).contiguous().reshape(upload_shape)

    # The split fixture stores each pair of output columns in a byte. Recover
    # checkpoint nibble pairs along K, one expert at a time to bound host memory,
    # then pack each 128-column sub-panel contiguously for 1D GM->UB/L1->L0B bursts.
    panel_cols = 256 if projection.startswith("routed_w2") else 128
    sub_panels = panel_cols // 128
    tiles = value.reshape(-1, n // 256, k // 256, 128, 2, 128)
    result = torch.empty_like(value, memory_format=torch.contiguous_format).reshape(-1, k // 32, n, 16)
    for i, tile in enumerate(tiles):
        lo, hi = tile.unbind(-2)
        even = (lo & 15) | ((hi & 15) << 4)
        odd = (lo >> 4) | (hi & 240)
        raw = torch.stack((even, odd), dim=-1).reshape(n // 256, k // 256, 128, 256)
        raw = raw.permute(0, 3, 1, 2).reshape(n, k // 2)
        result[i].copy_(pack_checkpoint_zn(raw))
    result = result.reshape(-1, k // 256, 8, n // panel_cols, sub_panels, 128, 16)
    return result.permute(0, 3, 1, 4, 2, 5, 6).contiguous().reshape(upload_shape)


def use_packed_decode_weights(capacity, local_experts, topk):
    """Select the decode panel layout from the active shape specialization."""
    del local_experts, topk
    return capacity <= 80 or 128 <= capacity <= 384


def forward_routed_weight_spec(
    name, device_shape, dtype, init_value, packed, prefix="", *, local_experts, sparse_zero_routed=False,
):
    """Keep the host/split fixture ABI; convert only MegaMoE's resident upload."""
    from functools import partial
    from golden.spec import SparseZero, TensorSpec

    projection = name.removeprefix(prefix).removesuffix("_packed")
    routed = projection in ("routed_w1", "routed_w2", "routed_w3")
    scales = projection in ("routed_w1_scale", "routed_w2_scale", "routed_w3_scale")
    shared = projection in ("shared_w1", "shared_w2", "shared_w3")
    if not name.startswith(prefix) or not (routed or scales or shared):
        return TensorSpec(name, device_shape, dtype, init_value=init_value)
    host_shape = device_shape
    if routed and packed:
        rows, columns = device_shape[-2:]
        if columns != FP4_PANEL_ROWS * MX_PACKED_LANE_COLS:
            raise ValueError(f"{name}: invalid packed FP4 panel width {columns}")
        host_shape = [*device_shape[:-2], rows * FP4_PANEL_ROWS, MX_PACKED_LANE_COLS]
    if host_shape == device_shape:
        # Retain the host's N-block axis so the harness can distinguish this
        # layout from resident ZN/DN even when both contain the same byte count.
        host_shape = [*device_shape[:-1], device_shape[-1] // 16, 16]
        if isinstance(init_value, torch.Tensor):
            init_value = init_value.reshape(host_shape)
        elif callable(init_value):
            original = init_value
            def init_value():
                return original().reshape(host_shape)
    sparse_zero = None
    if routed and sparse_zero_routed and init_value is None:
        sparse_zero = init_value = SparseZero(host_shape, dtype)
    pack = partial(_resident_weight, name=name, projection=projection, local_experts=local_experts,
                   upload_shape=device_shape, sparse_zero=sparse_zero)
    return TensorSpec(name, host_shape, dtype, init_value=init_value, resident="stacked",
                      pack_for_upload=pack, upload_shape=device_shape)


def golden_weight_views(tensors):
    """Give the unchanged split Torch reference its original matrix views."""
    return {name: value.flatten(-2) if name.startswith(("routed_w", "shared_w")) and value.shape[-1] == 16
            and (not name.startswith("shared_") or not name.endswith("_scale")) else value
            for name, value in tensors.items()}


def _moe_routed_m_tile(ep, tokens, topk, local_experts):
    """Choose the logical routed M-block split within 256-row physical blocks."""
    if ep == 8 and 256 <= tokens <= 384 and topk == 3 and local_experts in (2, 4):
        return 128 if tokens * topk > local_experts * 256 else 256
    return 256


def workspace_layout(ep, local_experts, tokens, topk, hidden, intermediate, *, input_rows=0):
    """Return workspace bytes and the offsets of its input payload and scales."""
    if ep not in (2, 4, 8) or local_experts <= 0 or tokens <= 0 or tokens % 16:
        raise ValueError("Invalid EP, expert count or physical token capacity")
    if hidden % 256 or intermediate % 256 or topk <= 0:
        raise ValueError("Invalid persistent MegaMoE shape")
    experts = ep * local_experts
    if not topk <= experts <= 1024:
        raise ValueError("TopK/expert count is outside the model contract")
    offset = 0

    def ceil_div(value, divisor):
        return (value + divisor - 1) // divisor

    def align(value, multiple):
        return (value + multiple - 1) // multiple * multiple

    def allocate(count, stride, alignment=None):
        nonlocal offset
        offset = align(offset, stride if alignment is None else alignment)
        offset += count * stride

    def fp8(rows, columns):
        allocate(rows * columns, 1, 512)
        allocate(rows * ceil_div(columns, 64), 2, 512)

    block_m = 256
    routed_m_tile = _moe_routed_m_tile(ep, tokens, topk, local_experts)
    max_m_blocks = ceil_div(ep * tokens * topk, routed_m_tile) + local_experts
    shared_m_blocks = ceil_div(tokens, block_m)
    max_progress_blocks = shared_m_blocks + max_m_blocks
    compute_blocks = 1 + ceil_div(32, hidden // 256) + ceil_div(96, intermediate // 128)
    ring_blocks = min(max_m_blocks, align(compute_blocks + 32, 16))
    full_rows, ring_rows = max_m_blocks * block_m, ring_blocks * block_m
    src_slots_per_expert = align(tokens * topk, 16)
    src_indices = experts * src_slots_per_expert
    src_m_end_gm_stride = align(align(ep, 8), 32)
    recv_count_rank_stride = align(local_experts, 32)

    allocate(1, 128)  # dispatch_epoch
    allocate(1, 128)  # retired
    allocate(4, 128)  # partial_barriers
    allocate(ep, 128)  # combine_ready_prefix
    allocate(ep * recv_count_rank_stride, 4, 128)  # expert_recv_count
    allocate(1, 4, 128)  # routed_m_block_count
    allocate(16 * max_progress_blocks, 128)  # progress.blocks
    allocate(32, 128)  # progress.num_issued_gemms
    allocate(32, 128)  # progress.metadata_ready
    allocate(local_experts * src_m_end_gm_stride, 4, 512)  # expert_src_m_end
    allocate(local_experts, 128)  # expert_src_m_stride
    allocate(src_indices, 8, 512)  # src_token_metadata
    allocate(src_indices, 4, 512)  # expert_token_topk_idx
    input_payload = align(offset, 512)
    input_scales = align(input_payload + tokens * hidden, 512)
    fp8(tokens, hidden)  # input.acts
    fp8(ring_rows, hidden)  # routed.l1_acts
    allocate(full_rows, 4, 512)  # routed.topk_weights
    allocate(full_rows, 4, 512)  # routed.src_metadata
    fp8(ring_rows, intermediate)  # routed.l2_acts
    allocate(ring_rows * hidden, 2, 512)  # routed.output
    allocate((topk + 1) * tokens * hidden, 2, 512)  # combine_input
    fp8(align(tokens, block_m), intermediate)  # shared_l2_acts
    allocate(tokens * topk, 4, 512)  # token_dst_metadata
    if input_rows > tokens:
        # Extend the symmetric input region without growing per-slab expert scratch.
        input_payload = align(offset, 512)
        input_scales = align(input_payload + input_rows * hidden, 512)
        fp8(input_rows, hidden)
    return align(offset, 2 * 1024 * 1024), input_payload, input_scales


def workspace_bytes(ep, local_experts, tokens, topk, hidden, intermediate):
    return workspace_layout(ep, local_experts, tokens, topk, hidden, intermediate)[0]


MEGAMOE_SOURCE = Path(__file__).parent / "kernels" / "megamoe.cpp"


def _megamoe_includes():
    from pypto.runtime import pto_isa_include_dir

    cann = Path(os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/latest"))
    include_dirs = [MEGAMOE_SOURCE.parent, pto_isa_include_dir()]
    for base in (cann / "compiler", cann, cann / (os.uname().machine + "-linux")):
        for relative in ("asc", "asc/include", "asc/include/basic_api", "include"):
            path = (base / relative).resolve()
            if path.is_dir() and path not in include_dirs:
                include_dirs.append(path)
    return tuple(include_dirs)


MEGAMOE_INCLUDES = _megamoe_includes()


@pl.jit.extern(
    core_type="mixed", aic_source=MEGAMOE_SOURCE, aiv_source=MEGAMOE_SOURCE,
    dual_aiv_dispatch=True, include_dirs=MEGAMOE_INCLUDES,
)
def _megamoe(
    indices: pl.Tensor, x: pl.Tensor, weights: pl.Tensor,
    w1: pl.Tensor, w1_scale: pl.Tensor, w3: pl.Tensor, w3_scale: pl.Tensor,
    w2: pl.Tensor, w2_scale: pl.Tensor,
    shared_w1: pl.Tensor, shared_w1_scale: pl.Tensor,
    shared_w3: pl.Tensor, shared_w3_scale: pl.Tensor,
    shared_w2: pl.Tensor, shared_w2_scale: pl.Tensor,
    workspace: pl.InOut[pld.DistributedTensor], output: pl.Out[pl.Tensor],
    active_tokens: pl.Scalar[pl.INT32],
    prepared_rows: pl.Scalar[pl.INDEX],
    source_row: pl.Scalar[pl.INDEX],
) -> None:
    ...


def prefill_reference_workspace_layout(ep, local_experts, tokens, topk, hidden, intermediate):
    """Return the native reference window size and its input payload and scale offsets."""
    if ep not in (2, 8) or not 16 <= tokens <= 32768 or tokens % 16:
        raise ValueError("Reference Prefill MegaMoE requires EP2 or EP8 and 16-aligned capacity up to 32768")
    if topk != TOPK or hidden != D or intermediate != MOE_INTER or not topk <= ep * local_experts <= 384:
        raise ValueError("Invalid DeepSeek-V4.1 reference Prefill MegaMoE shape")

    # Match layout::Workspace in kernels/prefill_megamoe_reference.cpp.
    sector_bytes = 128
    buffer_alignment = 512
    block_m = 256
    block_n = 256
    completion_blocks = 16
    max_experts = 1024
    max_ranks = 256
    aic_cores = 32
    offset = 0

    def ceil_div(value, divisor):
        return (value + divisor - 1) // divisor

    def align(value, multiple):
        return ceil_div(value, multiple) * multiple

    def allocate(count, stride, alignment=None):
        nonlocal offset
        start = align(offset, stride if alignment is None else alignment)
        offset = start + count * stride
        return start

    def fp8(rows, columns):
        payload = allocate(rows * columns, 1, buffer_alignment)
        scale = allocate(rows * ceil_div(columns, 64), 2, buffer_alignment)
        return payload, scale

    routed_assignments = ep * tokens * topk
    normal_blocks = ceil_div(routed_assignments, block_m)
    # The low-latency reservation never exceeds kNumFastSrcSlotsPerExpert rows.
    low_latency_tokens = min(tokens, completion_blocks * block_m)
    low_latency_blocks = ceil_div(ep * low_latency_tokens * topk, block_m // 2)
    max_m_blocks = max(normal_blocks, low_latency_blocks) + local_experts
    shared_m_blocks = ceil_div(tokens, block_m)
    max_progress_blocks = shared_m_blocks + max_m_blocks
    linear1_n_blocks = intermediate // (block_n // 2)
    linear2_n_blocks = hidden // block_n
    compute_blocks = 1 + ceil_div(aic_cores, linear2_n_blocks) + ceil_div(3 * aic_cores, linear1_n_blocks)
    ring_blocks = min(max_m_blocks, align(compute_blocks + 2 * completion_blocks, completion_blocks))
    full_rows = max_m_blocks * block_m
    ring_rows = ring_blocks * block_m
    src_slots_per_expert = align(tokens * topk, sector_bytes // 8)
    src_indices = ep * local_experts * src_slots_per_expert
    src_m_end_gm_stride = align(align(ep, 32 // 4), sector_bytes // 4)
    fast_src_slots_per_expert = completion_blocks * block_m

    allocate(1, sector_bytes)  # dispatch_epoch
    allocate(1, sector_bytes)  # retired
    allocate(max_ranks, sector_bytes)  # combine_ready_prefix
    allocate(max_experts, 4)  # expert_recv_count
    allocate(max_experts, 4)  # expert_recv_stats
    allocate(max_experts * fast_src_slots_per_expert, 8, buffer_alignment)  # fast_src_metadata
    allocate(1, 4, sector_bytes)  # routed_m_block_count
    allocate(4 * max_progress_blocks * 4, sector_bytes)  # progress.blocks
    allocate(aic_cores, sector_bytes)  # progress.num_issued_gemms
    allocate(aic_cores, sector_bytes)  # progress.metadata_ready
    allocate(local_experts * src_m_end_gm_stride, 4, buffer_alignment)  # expert_src_m_end
    allocate(local_experts, 4, sector_bytes)  # expert_src_m_stride
    allocate(src_indices, 8, buffer_alignment)  # src_token_metadata
    allocate(src_indices, 4, buffer_alignment)  # expert_token_topk_idx
    input_payload, input_scales = fp8(tokens, hidden)
    allocate(tokens * topk, 8, buffer_alignment)  # input.topk_idx
    allocate(tokens * topk, 4, buffer_alignment)  # input.topk_weights
    fp8(ring_rows, hidden)  # routed.l1_acts
    allocate(full_rows, 4, buffer_alignment)  # routed.topk_weights
    allocate(full_rows, 4, buffer_alignment)  # routed.src_metadata
    fp8(ring_rows, intermediate)  # routed.l2_acts
    allocate(ring_rows * hidden, 2, buffer_alignment)  # routed.output
    allocate((topk + 1) * tokens * hidden, 2, buffer_alignment)  # combine_input
    fp8(shared_m_blocks * block_m, intermediate)  # shared_l2_acts
    allocate(tokens * topk, 4, buffer_alignment)  # token_dst_metadata
    return align(offset, 2 * 1024 * 1024), input_payload, input_scales


def _prefill_reference_kernel(local_experts, topk, input_rows):
    """Build the shape-specialized reference Prefill MegaMoE entry."""
    kernels = Path(__file__).parent / "kernels"
    source = "prefill_megamoe_reference.cpp"
    workspace, payload_offset, scale_offset = prefill_reference_workspace_layout(
        EP_WORLD_SIZE, local_experts, MOE_TOKENS, topk, D, MOE_INTER,
    )
    values = dict(
        DEEPINFER_REFERENCE_FORWARD=1,
        DEEPINFER_REFERENCE_RANKS=EP_WORLD_SIZE,
        DEEPINFER_REFERENCE_LOCAL_EXPERTS=local_experts,
        DEEPINFER_REFERENCE_CAPACITY=MOE_TOKENS,
        DEEPINFER_REFERENCE_WORKSPACE_BYTES=workspace,
        DEEPINFER_REFERENCE_PAYLOAD_OFFSET=payload_offset,
        DEEPINFER_REFERENCE_SCALE_OFFSET=scale_offset,
    )
    text = "".join(f"#define {name} {value}\n" for name, value in values.items())
    text += f'#include "{source}"\n'
    digest = hashlib.sha256(text.encode())
    digest.update((kernels / source).read_bytes())
    cache = Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache")))
    directory = cache / "pypto-lib" / "megamoe" / digest.hexdigest()
    wrapper = directory / "entry.cpp"
    if not wrapper.exists():
        directory.mkdir(parents=True, exist_ok=True)
        temporary = directory / f"entry.{os.getpid()}.tmp"
        temporary.write_text(text)
        temporary.replace(wrapper)
    elif wrapper.read_text() != text:
        raise RuntimeError("MegaMoE source cache mismatch")
    cann = Path(os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest"))
    from pypto.runtime import pto_isa_include_dir
    include_dirs = [kernels, pto_isa_include_dir()]
    relatives = ("asc", "asc/include", "include", "asc/include/basic_api")
    for base in (cann / "compiler", cann, cann / (os.uname().machine + "-linux")):
        for relative in relatives:
            path = (base / relative).resolve()
            if path.is_dir() and path not in include_dirs:
                include_dirs.append(path)
    return pl.jit.extern(core_type="mixed", aic_source=wrapper, aiv_source=wrapper,
                         dual_aiv_dispatch=True, include_dirs=tuple(include_dirs))


@lru_cache(maxsize=None)
def specialize_prefill_megamoe(local_experts, topk, input_rows, *, reference=False):
    """Bind the reference Prefill kernel that reads a slab of the chunk's input."""
    if not reference:
        raise ValueError("the default Prefill path uses the module-level _megamoe entry")

    @_prefill_reference_kernel(local_experts, topk, input_rows)
    def _prefill_megamoe(
        indices: pl.Tensor, x: pl.Tensor, weights: pl.Tensor,
        w1: pl.Tensor, w1_scale: pl.Tensor, w3: pl.Tensor, w3_scale: pl.Tensor,
        w2: pl.Tensor, w2_scale: pl.Tensor,
        shared_w1: pl.Tensor, shared_w1_scale: pl.Tensor,
        shared_w3: pl.Tensor, shared_w3_scale: pl.Tensor,
        shared_w2: pl.Tensor, shared_w2_scale: pl.Tensor,
        workspace: pl.InOut[pld.DistributedTensor], output: pl.Out[pl.Tensor],
        active_tokens: pl.Scalar[pl.INT32],
        source_row: pl.Scalar[pl.INDEX],
    ) -> None:
        ...

    return _prefill_megamoe


@pl.jit.inline(auto_scope=False)
def megamoe(
    indices: pl.Tensor,
    normalized: pl.Tensor,
    weights: pl.Tensor,
    output: pl.Tensor,
    w1: pl.Tensor,
    w1_scale: pl.Tensor[None, pl.FP8E8M0, pl.MX_B_NN],
    w3: pl.Tensor,
    w3_scale: pl.Tensor[None, pl.FP8E8M0, pl.MX_B_NN],
    w2: pl.Tensor,
    w2_scale: pl.Tensor[None, pl.FP8E8M0, pl.MX_B_NN],
    shared_w1: pl.Tensor,
    shared_w1_scale: pl.Tensor[None, pl.FP8E8M0, pl.MX_B_NN],
    shared_w3: pl.Tensor,
    shared_w3_scale: pl.Tensor[None, pl.FP8E8M0, pl.MX_B_NN],
    shared_w2: pl.Tensor,
    shared_w2_scale: pl.Tensor[None, pl.FP8E8M0, pl.MX_B_NN],
    workspace: pld.DistributedTensor,
    num_tokens: pl.Scalar[pl.INT32],
    prepared_input: pl.constexpr,
):
    """Launch the mixed-core MegaMoE kernel on a single physical slab."""
    if prepared_input:
        prepared_rows = pl.tensor.dim(indices, 0)
    else:
        prepared_rows = 0
    # The workspace InOut dependency orders the mixed kernel after MegaMHC.
    with pl.spmd(pl.system.available_cluster_count(), sync_start=True, name_hint="megamoe") as ready:
        _megamoe(
            indices, normalized, weights,
            w1, w1_scale, w3, w3_scale, w2, w2_scale,
            shared_w1, shared_w1_scale, shared_w3, shared_w3_scale, shared_w2, shared_w2_scale,
            workspace, output, num_tokens, prepared_rows, 0,
        )
    return ready


@pl.jit.inline(auto_scope=False)
def megamoe_slab(
    indices: pl.Tensor,
    normalized: pl.Tensor,
    weights: pl.Tensor,
    output: pl.Tensor,
    w1: pl.Tensor,
    w1_scale: pl.Tensor[None, pl.FP8E8M0, pl.MX_B_NN],
    w3: pl.Tensor,
    w3_scale: pl.Tensor[None, pl.FP8E8M0, pl.MX_B_NN],
    w2: pl.Tensor,
    w2_scale: pl.Tensor[None, pl.FP8E8M0, pl.MX_B_NN],
    shared_w1: pl.Tensor,
    shared_w1_scale: pl.Tensor[None, pl.FP8E8M0, pl.MX_B_NN],
    shared_w3: pl.Tensor,
    shared_w3_scale: pl.Tensor[None, pl.FP8E8M0, pl.MX_B_NN],
    shared_w2: pl.Tensor,
    shared_w2_scale: pl.Tensor[None, pl.FP8E8M0, pl.MX_B_NN],
    workspace: pld.DistributedTensor,
    num_tokens: pl.Scalar[pl.INT32],
    source_row: pl.Scalar[pl.INDEX],
    input_rows: pl.constexpr,
):
    """Launch the mixed-core MegaMoE kernel on one slab of a prepared chunk input."""
    # The workspace InOut dependency orders both expert reads after MegaMHC.
    with pl.spmd(pl.system.available_cluster_count(), sync_start=True, name_hint="megamoe") as ready:
        _megamoe(
            indices, normalized, weights,
            w1, w1_scale, w3, w3_scale, w2, w2_scale,
            shared_w1, shared_w1_scale, shared_w3, shared_w3_scale, shared_w2, shared_w2_scale,
            workspace, output, num_tokens, input_rows, source_row,
        )
    return ready


def compare_active_moe_rows(counts, compare, *, zero_tail=False):
    """Apply the error budget per rank and optionally require zero output padding."""
    active_rows = [int(count) for count in counts]

    def compare_ranks(actual, expected, **kwargs):
        if actual.shape != expected.shape:
            return False, "MoE output shape mismatch"
        for rank, active in enumerate(active_rows):
            if active:
                ok, detail = compare(actual[rank, :active], expected[rank, :active], **kwargs)
                if not ok:
                    return False, f"rank {rank} active rows [:{active}] failed\n{detail}"
            if zero_tail and bool(actual[rank, active:].count_nonzero()):
                return False, f"rank {rank} has nonzero inactive output"
        return True, ""

    return compare_ranks


@pl.jit(auto_scope=False)
def local_compute_test(
    normalized: pl.Tensor[[N_LOCAL_EXPERTS, RECV_MAX, D], pl.BF16],
    recv_weights: pl.Tensor[[N_LOCAL_EXPERTS, RECV_MAX], pl.FP32],
    recv_expert_count: pl.Tensor[[N_LOCAL_EXPERTS, 1], pl.INT32],
    routed_w1_packed: pl.Tensor[[N_LOCAL_EXPERTS, MX_W1_PACKED_ROWS, MX_PACKED_LANE_COLS], pl.UINT8],
    routed_w1_scale: pl.Tensor[[N_LOCAL_EXPERTS * K_SCALE, MOE_INTER], pl.FP8E8M0, pl.MX_B_NN],
    routed_w3_packed: pl.Tensor[[N_LOCAL_EXPERTS, MX_W3_PACKED_ROWS, MX_PACKED_LANE_COLS], pl.UINT8],
    routed_w3_scale: pl.Tensor[[N_LOCAL_EXPERTS * K_SCALE, MOE_INTER], pl.FP8E8M0, pl.MX_B_NN],
    routed_w2_packed: pl.Tensor[[N_LOCAL_EXPERTS, MX_W2_PACKED_ROWS, MX_PACKED_LANE_COLS], pl.UINT8],
    routed_w2_scale: pl.Tensor[[N_LOCAL_EXPERTS * H_SCALE, D], pl.FP8E8M0, pl.MX_B_NN],
    shared_w1: pl.Tensor[[D, MOE_INTER], pl.FP8E4M3FN],
    shared_w1_scale: pl.Tensor[[K_SCALE, MOE_INTER], pl.FP8E8M0, pl.MX_B_NN],
    shared_w3: pl.Tensor[[D, MOE_INTER], pl.FP8E4M3FN],
    shared_w3_scale: pl.Tensor[[K_SCALE, MOE_INTER], pl.FP8E8M0, pl.MX_B_NN],
    shared_w2: pl.Tensor[[MOE_INTER, D], pl.FP8E4M3FN],
    shared_w2_scale: pl.Tensor[[H_SCALE, D], pl.FP8E8M0, pl.MX_B_NN],
    workspace: pld.DistributedTensor,
    routed_y: pl.InOut[pl.Tensor[[N_LOCAL_EXPERTS * RECV_MAX, D], pl.BF16]],
    rank: pl.Scalar[pl.INT32],
):
    """Validate expert rows through the production EP pipeline."""
    recv_x_flat = pl.reshape(normalized, [N_LOCAL_EXPERTS * RECV_MAX, D])
    indices = pl.create_tensor([MOE_TOKENS, TOPK], dtype=pl.INT32)
    route_weights = pl.create_tensor([MOE_TOKENS, TOPK], dtype=pl.FP32)
    output = pl.create_tensor([MOE_TOKENS, D], dtype=pl.BF16)
    completed = pl.array.create(1, pl.TASK_ID)
    completed[0] = pl.system.task_dummy(deps=[])
    peer = (rank + 1) % EP_WORLD_SIZE
    for expert in pl.range(N_LOCAL_EXPERTS):
        count = pl.read(recv_expert_count, [expert, 0])
        for begin in pl.range(0, RECV_MAX, MOE_TOKENS):
            active = pl.max(0, pl.min(MOE_TOKENS, count - begin))
            source_row = expert * RECV_MAX + begin
            source = pl.slice(recv_x_flat, [MOE_TOKENS, D], [source_row, 0])
            with pl.spmd(1, name_hint="expert_test_routes", deps=[completed[0]]):
                writer = pl.tile.get_block_idx()
                for row in pl.range(writer, MOE_TOKENS):
                    for slot in pl.range(TOPK):
                        index = pl.cast(-1, pl.INT32)
                        weight = pl.cast(0.0, pl.FP32)
                        if row < active and slot == 0:
                            index = pl.cast(peer * N_LOCAL_EXPERTS + expert, pl.INT32)
                            weight = pl.read(recv_weights, [expert, begin + row])
                        pl.write(indices, [row, slot], index)
                        pl.write(route_weights, [row, slot], weight)
            down_ready = megamoe(
                indices, source, route_weights, output,
                routed_w1_packed, routed_w1_scale, routed_w3_packed, routed_w3_scale,
                routed_w2_packed, routed_w2_scale,
                shared_w1, shared_w1_scale, shared_w3, shared_w3_scale, shared_w2, shared_w2_scale,
                workspace, active, prepared_input=False,
            )
            with pl.spmd(64, name_hint="ffn_copy", deps=[down_ready]) as copied:
                core = pl.tile.get_block_idx()
                for work in pl.range(core, (active + 1) // 2, 64):
                    local_row = work * 2
                    valid = pl.min(2, active - local_row)
                    result = pl.load(output, [local_row, 0], [2, D], valid_shape=[valid, D])
                    masked = pl.set_validshape(result, valid, D)
                    routed_y = pl.store(masked, [source_row + local_row, 0], routed_y)
            completed[0] = copied
    return routed_y


_LOCAL_COMPUTE_WINDOW_BYTES = workspace_bytes(EP_WORLD_SIZE, N_LOCAL_EXPERTS, MOE_TOKENS, TOPK, D, MOE_INTER)


@pl.jit.host
def distributed_compute_test(
    normalized: pl.Tensor[[EP_WORLD_SIZE, N_LOCAL_EXPERTS, RECV_MAX, D], pl.BF16],
    recv_weights: pl.Tensor[[EP_WORLD_SIZE, N_LOCAL_EXPERTS, RECV_MAX], pl.FP32],
    recv_expert_count: pl.Tensor[[EP_WORLD_SIZE, N_LOCAL_EXPERTS, 1], pl.INT32],
    routed_w1_packed: pl.Tensor[[EP_WORLD_SIZE, N_LOCAL_EXPERTS, MX_W1_PACKED_ROWS, MX_PACKED_LANE_COLS], pl.UINT8],
    routed_w1_scale: pl.Tensor[[EP_WORLD_SIZE, N_LOCAL_EXPERTS * K_SCALE, MOE_INTER], pl.FP8E8M0],
    routed_w3_packed: pl.Tensor[[EP_WORLD_SIZE, N_LOCAL_EXPERTS, MX_W3_PACKED_ROWS, MX_PACKED_LANE_COLS], pl.UINT8],
    routed_w3_scale: pl.Tensor[[EP_WORLD_SIZE, N_LOCAL_EXPERTS * K_SCALE, MOE_INTER], pl.FP8E8M0],
    routed_w2_packed: pl.Tensor[[EP_WORLD_SIZE, N_LOCAL_EXPERTS, MX_W2_PACKED_ROWS, MX_PACKED_LANE_COLS], pl.UINT8],
    routed_w2_scale: pl.Tensor[[EP_WORLD_SIZE, N_LOCAL_EXPERTS * H_SCALE, D], pl.FP8E8M0],
    shared_w1: pl.Tensor[[EP_WORLD_SIZE, D, MOE_INTER], pl.FP8E4M3FN],
    shared_w1_scale: pl.Tensor[[EP_WORLD_SIZE, K_SCALE, MOE_INTER], pl.FP8E8M0],
    shared_w3: pl.Tensor[[EP_WORLD_SIZE, D, MOE_INTER], pl.FP8E4M3FN],
    shared_w3_scale: pl.Tensor[[EP_WORLD_SIZE, K_SCALE, MOE_INTER], pl.FP8E8M0],
    shared_w2: pl.Tensor[[EP_WORLD_SIZE, MOE_INTER, D], pl.FP8E4M3FN],
    shared_w2_scale: pl.Tensor[[EP_WORLD_SIZE, H_SCALE, D], pl.FP8E8M0],
    routed_y: pl.InOut[pl.Tensor[[EP_WORLD_SIZE, N_LOCAL_EXPERTS * RECV_MAX, D], pl.BF16]],
):
    """Run guarded expert-row validation across EP peers."""
    storage = pld.alloc_window_buffer([_LOCAL_COMPUTE_WINDOW_BYTES], dtype=pl.UINT8)
    for rank in pl.range(pld.world_size()):
        workspace = pld.window(storage, [_LOCAL_COMPUTE_WINDOW_BYTES], dtype=pl.UINT8)
        w1_scale: pl.Tensor[[N_LOCAL_EXPERTS * K_SCALE, MOE_INTER], pl.FP8E8M0, pl.MX_B_NN] = routed_w1_scale[rank]
        w3_scale: pl.Tensor[[N_LOCAL_EXPERTS * K_SCALE, MOE_INTER], pl.FP8E8M0, pl.MX_B_NN] = routed_w3_scale[rank]
        w2_scale: pl.Tensor[[N_LOCAL_EXPERTS * H_SCALE, D], pl.FP8E8M0, pl.MX_B_NN] = routed_w2_scale[rank]
        sw1_scale: pl.Tensor[[K_SCALE, MOE_INTER], pl.FP8E8M0, pl.MX_B_NN] = shared_w1_scale[rank]
        sw3_scale: pl.Tensor[[K_SCALE, MOE_INTER], pl.FP8E8M0, pl.MX_B_NN] = shared_w3_scale[rank]
        sw2_scale: pl.Tensor[[H_SCALE, D], pl.FP8E8M0, pl.MX_B_NN] = shared_w2_scale[rank]
        local_compute_test(
            normalized[rank], recv_weights[rank], recv_expert_count[rank],
            routed_w1_packed[rank], w1_scale, routed_w3_packed[rank], w3_scale, routed_w2_packed[rank], w2_scale,
            shared_w1[rank], sw1_scale, shared_w3[rank], sw3_scale, shared_w2[rank], sw2_scale,
            workspace, routed_y[rank], rank, device=rank,
        )


def golden_expert_shared(tensors):
    """Reference for MXFP8 W1/W3, SwiGLU requantization, and MXFP8 W2."""
    import torch.nn.functional as F

    from quant import unpack_mx_scale_codes as decode_e8m0_codes, quantize_mxfp8_upward_e8m0 as host_quant_mxfp8
    from gemm import golden_gemm_mxfp8_to_fp32_dequantized as matmul_mx_golden

    rows = tensors["sh"].shape[0]
    x_fp8 = tensors["x_local"][:rows]
    x_scale_codes = tensors["x_local_scale"].reshape(-1, K_SCALE)
    x_scale = decode_e8m0_codes(x_scale_codes, side="a")[:rows]
    w1_fp8 = tensors["shared_w1"]
    w1_scale = decode_e8m0_codes(tensors["shared_w1_scale"], side="b")
    w3_fp8 = tensors["shared_w3"]
    w3_scale = decode_e8m0_codes(tensors["shared_w3_scale"], side="b")
    w2_fp8 = tensors["shared_w2"]
    w2_scale = decode_e8m0_codes(tensors["shared_w2_scale"], side="b")

    sh_gate = matmul_mx_golden(x_fp8, x_scale, w1_fp8, w1_scale).bfloat16().float()
    sh_up = matmul_mx_golden(x_fp8, x_scale, w3_fp8, w3_scale).bfloat16().float()
    if SWIGLU_LIMIT > 0:
        sh_gate = sh_gate.clamp(max=SWIGLU_LIMIT)
        sh_up = sh_up.clamp(-SWIGLU_LIMIT, SWIGLU_LIMIT)
    sh_h = F.silu(sh_gate) * sh_up
    sh_h_fp8, sh_h_scale = host_quant_mxfp8(sh_h)
    sh = matmul_mx_golden(sh_h_fp8, sh_h_scale, w2_fp8, w2_scale)

    tensors["sh"][:] = sh.to(torch.bfloat16)


def golden_expert_routed(tensors):
    """Torch reference for MXFP4-grid W1/W3/W2 with MXFP8 activations."""
    import torch.nn.functional as F

    from quant import quantize_mxfp8_upward_e8m0, unpack_mxfp4_weight_tiles
    from quant import unpack_mx_scale_codes as decode_e8m0_codes
    from gemm import golden_gemm_mxfp8_to_fp32_dequantized as matmul_mx_golden

    recv_x = tensors["recv_x"]
    local_experts, recv_max, _ = recv_x.shape
    recv_scale_codes = tensors["recv_mx_scale"].reshape(local_experts * recv_max, K_SCALE)
    recv_scale_decoded = decode_e8m0_codes(recv_scale_codes, side="a")
    recv_mx_scale = recv_scale_decoded.reshape(local_experts, recv_max, K_SCALE)
    recv_weights = tensors["recv_weights"].float()
    recv_expert_count = tensors["recv_expert_count"]
    w1_scale = decode_e8m0_codes(tensors['routed_w1_scale'], side='b').reshape(local_experts, K_SCALE, MOE_INTER)
    w3_scale = decode_e8m0_codes(tensors['routed_w3_scale'], side='b').reshape(local_experts, K_SCALE, MOE_INTER)
    w2_scale = decode_e8m0_codes(tensors['routed_w2_scale'], side='b').reshape(local_experts, H_SCALE, D)

    recv_y = torch.zeros(local_experts, recv_max, D)
    for e in range(local_experts):
        n_rows = int(recv_expert_count[e, 0].item())
        if n_rows == 0:
            continue
        x_sub = recv_x[e, :n_rows, :]
        x_scale = recv_mx_scale[e, :n_rows, :]
        w_per_row = recv_weights[e, :n_rows].reshape(-1, 1)
        w1_packed = tensors['routed_w1_packed'][e].reshape(
            2 * (D // MX_K_TILE) * (MOE_INTER // MX_MM_INTER_TILE), MX_K_TILE * MX_MM_INTER_TILE // 4,
        )
        w1_fp8 = unpack_mxfp4_weight_tiles(w1_packed, D, MOE_INTER, MX_K_TILE, MX_MM_INTER_TILE)
        w3_packed = tensors['routed_w3_packed'][e].reshape(
            2 * (D // MX_K_TILE) * (MOE_INTER // MX_MM_INTER_TILE), MX_K_TILE * MX_MM_INTER_TILE // 4,
        )
        w3_fp8 = unpack_mxfp4_weight_tiles(w3_packed, D, MOE_INTER, MX_K_TILE, MX_MM_INTER_TILE)
        w2_packed = tensors['routed_w2_packed'][e].reshape(
            2 * (MOE_INTER // MX_K_TILE) * (D // MX_W2_D_OUT_TILE), MX_K_TILE * MX_W2_D_OUT_TILE // 4,
        )
        w2_fp8 = unpack_mxfp4_weight_tiles(w2_packed, MOE_INTER, D, MX_K_TILE, MX_W2_D_OUT_TILE)

        gate = matmul_mx_golden(x_sub, x_scale, w1_fp8, w1_scale[e]).bfloat16().float()
        up = matmul_mx_golden(x_sub, x_scale, w3_fp8, w3_scale[e]).bfloat16().float()
        if SWIGLU_LIMIT > 0:
            gate = gate.clamp(max=SWIGLU_LIMIT)
            up = up.clamp(-SWIGLU_LIMIT, SWIGLU_LIMIT)
        h = F.silu(gate) * up * w_per_row
        h_fp8, h_scale_codes = quantize_mxfp8_upward_e8m0(h)
        y = matmul_mx_golden(h_fp8, h_scale_codes, w2_fp8, w2_scale[e]).to(torch.bfloat16).float()
        recv_y[e, :n_rows, :] = y

    tensors["recv_y"][:] = recv_y.to(torch.bfloat16)


# Routed-expert across-layer mean dequantization standard deviations.
ROUTED_DEQUANT_STD = {"w1": 2.47e-2, "w2": 2.44e-2, "w3": 2.46e-2}


def gen_routed_mxfp4_weights(n_experts, dequant_std, seed_base=0):
    """Generate checkpoint-style packed MXFP4 routed weights and scales."""
    from concurrent.futures import ThreadPoolExecutor

    from quant import pack_mx_b_scale, pack_mxfp4_weight_tiles, quantize_mxfp4_weight

    w1_weights = torch.empty((n_experts, MX_W1_PACKED_ROWS, MX_PACKED_LANE_COLS), dtype=torch.uint8)
    w3_weights = torch.empty_like(w1_weights)
    w2_weights = torch.empty((n_experts, MX_W2_PACKED_ROWS, MX_PACKED_LANE_COLS), dtype=torch.uint8)
    w1_scales = torch.empty((n_experts, D // MX_GROUP, MOE_INTER), dtype=torch.uint8)
    w3_scales = torch.empty_like(w1_scales)
    w2_scales = torch.empty((n_experts, MOE_INTER // MX_GROUP, D), dtype=torch.uint8)

    def generate_expert(e):
        seed = seed_base + e * 3
        generator = torch.Generator().manual_seed(seed)
        w1, w1s = quantize_mxfp4_weight(torch.randn(MOE_INTER, D, generator=generator) * dequant_std['w1'])
        w3, w3s = quantize_mxfp4_weight(torch.randn(MOE_INTER, D, generator=generator) * dequant_std['w3'])
        w2, w2s = quantize_mxfp4_weight(torch.randn(D, MOE_INTER, generator=generator) * dequant_std['w2'])
        w1_tiles = pack_mxfp4_weight_tiles(w1, MX_K_TILE, MX_MM_INTER_TILE)
        w1_weights[e] = w1_tiles.reshape(MX_W1_PACKED_ROWS, MX_PACKED_LANE_COLS)
        w3_tiles = pack_mxfp4_weight_tiles(w3, MX_K_TILE, MX_MM_INTER_TILE)
        w3_weights[e] = w3_tiles.reshape(MX_W3_PACKED_ROWS, MX_PACKED_LANE_COLS)
        w2_tiles = pack_mxfp4_weight_tiles(w2, MX_K_TILE, MX_W2_D_OUT_TILE)
        w2_weights[e] = w2_tiles.reshape(MX_W2_PACKED_ROWS, MX_PACKED_LANE_COLS)
        w1_scales[e] = w1s.transpose(0, 1).contiguous().view(torch.uint8)
        w3_scales[e] = w3s.transpose(0, 1).contiguous().view(torch.uint8)
        w2_scales[e] = w2s.transpose(0, 1).contiguous().view(torch.uint8)

    with ThreadPoolExecutor(max_workers=min(4, n_experts)) as pool:
        list(pool.map(generate_expert, range(n_experts)))

    def pack_expert_scales(scales):
        packed = pack_mx_b_scale(scales.flatten(0, 1))
        e8m0 = getattr(torch, "float8_e8m0fnu", None)
        return packed.view(e8m0) if e8m0 is not None else packed

    return (
        w1_weights, pack_expert_scales(w1_scales),
        w3_weights, pack_expert_scales(w3_scales),
        w2_weights, pack_expert_scales(w2_scales),
    )


OUTPUT_SENTINEL = 37.0
TAIL_COUNTS = (15, 16, 17, 63, 64, 65, 127, 128, 129, 255, 256, 257)


def golden_local_compute(tensors):
    """Fill active local output rows through the production expert golden."""
    values = dict(tensors)
    values["recv_y"] = torch.empty_like(tensors["routed_y"]).reshape_as(tensors["recv_x"])
    golden_expert_routed(values)
    output = tensors["routed_y"].reshape_as(tensors["recv_x"])
    for expert, count in enumerate(tensors["recv_expert_count"].reshape(-1).tolist()):
        output[expert, :count] = values["recv_y"][expert, :count]


def compare_local_compute(actual, expected, *, inputs, **kwargs):
    """Compare active expert rows and require exact inactive output guards."""
    from golden import ratio_reldiff

    actual_rows = actual.reshape(inputs["recv_expert_count"].numel(), -1, D)
    expected_rows = expected.reshape_as(actual_rows)
    comparator = ratio_reldiff(diff_thd=2e-3, pct_thd=0.01)
    for expert, count in enumerate(inputs["recv_expert_count"].reshape(-1).tolist()):
        if not torch.equal(actual_rows[expert, count:], expected_rows[expert, count:]):
            return False, f"expert {expert}: inactive output rows changed"
        passed, message = comparator(actual_rows[expert, :count], expected_rows[expert, :count], inputs=inputs, **kwargs)
        if not passed:
            return False, f"expert {expert}, count {count}: {message}"
    return True, ""


def effective_tail_counts():
    """Return tail counts representable by the configured receive capacity."""
    return tuple(count for count in TAIL_COUNTS if count <= RECV_MAX)


def validation_counts(case="bounds", *, tail_offset=0, local_experts=N_LOCAL_EXPERTS):
    """Return bounded empty, row-tile-tail, and receive-capacity workloads."""
    if case == "zero":
        pattern = (0,)
    elif case == "full":
        pattern = (RECV_MAX,)
    elif case == "balanced":
        pattern = (36,)
    elif case == "sparse":
        pattern = (0, 1, 65, 257)
    elif case == "tails":
        pattern = effective_tail_counts()
    elif case == "bounds":
        pattern = (0, 1, RECV_MAX - 1, RECV_MAX)
    else:
        raise ValueError(f"Unknown local compute case: {case}")
    values = [min(RECV_MAX, pattern[(expert + tail_offset) % len(pattern)]) for expert in range(local_experts)]
    return torch.tensor(values, dtype=torch.int32).reshape(local_experts, 1)


def build_tensor_specs(case="bounds", *, tail_offset=0, seed=20261028, local_experts=N_LOCAL_EXPERTS):
    """Build local compute tensors with poisoned inactive capacity and lazy packed weights."""
    from functools import cache

    from golden import TensorSpec
    from quant import pack_mx_a_scale, quantize_mxfp8_upward_e8m0

    counts = validation_counts(case, tail_offset=tail_offset, local_experts=local_experts)

    @cache
    def receive_inputs():
        generator = torch.Generator().manual_seed(seed)
        source = torch.randn(local_experts, RECV_MAX, D, dtype=torch.bfloat16, generator=generator)
        payload, codes = quantize_mxfp8_upward_e8m0(source.reshape(-1, D).float())
        payload = payload.reshape(local_experts, RECV_MAX, D)
        codes = codes.reshape(local_experts, RECV_MAX, K_SCALE).view(torch.uint8)
        route_weights = torch.rand(local_experts, RECV_MAX, generator=generator)
        for expert, count in enumerate(counts.reshape(-1).tolist()):
            payload.view(torch.uint8)[expert, count:] = 127
            codes[expert, count:] = 255
            route_weights[expert, count:] = float("nan")
        packed_codes = pack_mx_a_scale(codes.reshape(-1, K_SCALE)).view(torch.float8_e8m0fnu)
        return payload, packed_codes.reshape(1, -1), route_weights

    @cache
    def routed_weights():
        return gen_routed_mxfp4_weights(local_experts, ROUTED_DEQUANT_STD, seed_base=10)

    fp8 = torch.float8_e4m3fn
    e8m0 = torch.float8_e8m0fnu
    return [
        TensorSpec("recv_x", [local_experts, RECV_MAX, D], fp8, init_value=lambda: receive_inputs()[0]),
        TensorSpec("recv_mx_scale", [1, local_experts * RECV_MAX * K_SCALE], e8m0, init_value=lambda: receive_inputs()[1]),
        TensorSpec("recv_weights", [local_experts, RECV_MAX], torch.float32, init_value=lambda: receive_inputs()[2]),
        TensorSpec("recv_expert_count", [local_experts, 1], torch.int32, init_value=counts),
        TensorSpec("routed_w1_packed", [local_experts, MX_W1_PACKED_ROWS, MX_PACKED_LANE_COLS], torch.uint8, init_value=lambda: routed_weights()[0]),
        TensorSpec("routed_w1_scale", [local_experts * K_SCALE, MOE_INTER], e8m0, init_value=lambda: routed_weights()[1]),
        TensorSpec("routed_w3_packed", [local_experts, MX_W3_PACKED_ROWS, MX_PACKED_LANE_COLS], torch.uint8, init_value=lambda: routed_weights()[2]),
        TensorSpec("routed_w3_scale", [local_experts * K_SCALE, MOE_INTER], e8m0, init_value=lambda: routed_weights()[3]),
        TensorSpec("routed_w2_packed", [local_experts, MX_W2_PACKED_ROWS, MX_PACKED_LANE_COLS], torch.uint8, init_value=lambda: routed_weights()[4]),
        TensorSpec("routed_w2_scale", [local_experts * H_SCALE, D], e8m0, init_value=lambda: routed_weights()[5]),
        TensorSpec("routed_y", [local_experts * RECV_MAX, D], torch.bfloat16, init_value=OUTPUT_SENTINEL),
    ]


def golden_distributed_compute(tensors):
    """Apply the unchanged guarded expert golden to every source rank."""
    from quant import pack_mx_a_scale, quantize_mxfp8_upward_e8m0

    for rank in range(EP_WORLD_SIZE):
        local = golden_weight_views({name: value[rank] for name, value in tensors.items()})
        payload, codes = quantize_mxfp8_upward_e8m0(local["normalized"].reshape(-1, D).float())
        local["recv_x"] = payload.reshape(N_LOCAL_EXPERTS, RECV_MAX, D)
        local["recv_mx_scale"] = pack_mx_a_scale(codes).reshape(1, -1)
        golden_local_compute(local)


def golden_shared_compute(tensors):
    """Isolate the shared projections on one token per rank with no routed contribution."""
    from quant import pack_mx_a_scale, quantize_mxfp8_upward_e8m0

    for rank in range(EP_WORLD_SIZE):
        local = golden_weight_views({name: value[rank] for name, value in tensors.items()})
        x = local["normalized"][0, :MOE_TOKENS].float()
        local["x_local"], scale = quantize_mxfp8_upward_e8m0(x)
        local["x_local_scale"] = pack_mx_a_scale(scale)
        local["sh"] = torch.empty_like(x, dtype=torch.bfloat16)
        golden_expert_shared(local)
        local["routed_y"][0] = local["sh"][0]


def compare_distributed_compute(actual, expected, *, inputs, **kwargs):
    """Check each source rank with the original expert-row comparator."""
    for rank in range(EP_WORLD_SIZE):
        local_inputs = {name: value[rank] for name, value in inputs.items()}
        passed, message = compare_local_compute(actual[rank], expected[rank], inputs=local_inputs, **kwargs)
        if not passed:
            return False, f"rank {rank}: {message}"
    return True, ""


def build_distributed_tensor_specs(case="bounds", *, tail_offset=0):
    """Build independent peer inputs, replicated expert weights, and neutral shared weights."""
    from golden import TensorSpec

    from quant import pack_mx_b_scale

    shared_only = case == "shared"
    local_specs = [
        build_tensor_specs("zero" if shared_only else case, tail_offset=tail_offset + rank, seed=20261028 + rank, local_experts=N_LOCAL_EXPERTS)
        for rank in range(EP_WORLD_SIZE)
    ]

    def normalized():
        rows = []
        for rank in range(EP_WORLD_SIZE):
            g = torch.Generator().manual_seed(20261028 + rank)
            x = torch.randn(N_LOCAL_EXPERTS, RECV_MAX, D, dtype=torch.bfloat16, generator=g)
            counts = next(s for s in local_specs[rank] if s.name == "recv_expert_count").create_tensor()
            for e, count in enumerate(counts.flatten().tolist()):
                x[e, count:] = float("nan")
            rows.append(x)
        return torch.stack(rows)

    def shared_normalized():
        x = torch.zeros(EP_WORLD_SIZE, N_LOCAL_EXPERTS, RECV_MAX, D, dtype=torch.bfloat16)
        blocks = torch.arange(D // 256, dtype=torch.float32)
        panel_values = (0.5 + 0.125 * (blocks % 5)).to(torch.bfloat16).repeat_interleave(256)
        for rank in range(EP_WORLD_SIZE):
            x[rank, 0, 0] = torch.roll(panel_values, shifts=rank * 256)
        return x

    specs = [TensorSpec("normalized", [EP_WORLD_SIZE, N_LOCAL_EXPERTS, RECV_MAX, D], torch.bfloat16,
                        init_value=shared_normalized if shared_only else normalized)]
    for index, local in enumerate(local_specs[0][:-1]):
        if local.name in ("recv_x", "recv_mx_scale"):
            continue
        shape = [EP_WORLD_SIZE, *local.shape]
        resident = "stacked" if local.name.startswith("routed_") else None
        initializers = tuple(local_specs[rank][index].init_value for rank in range(EP_WORLD_SIZE))
        if resident:
            initializers = (local.init_value,) * EP_WORLD_SIZE

        def initialize(values=initializers):
            return torch.stack([value() if callable(value) else value for value in values])

        init = initialize
        if shared_only:
            if local.name == "recv_expert_count":
                init = torch.zeros(shape, dtype=local.dtype)
                init[:, 0, 0] = 1
            else:
                init = 1 if local.name.endswith("_scale") else 0
        if local.name.startswith("routed_"):
            specs.append(forward_routed_weight_spec(local.name, shape, local.dtype, init, False,
                                                    local_experts=N_LOCAL_EXPERTS))
        else:
            specs.append(TensorSpec(local.name, shape, local.dtype, init_value=init, resident=resident))
    for layer_idx, (layer, rows, columns) in enumerate((("w1", D, MOE_INTER), ("w3", D, MOE_INTER), ("w2", MOE_INTER, D))):
        shape = [EP_WORLD_SIZE, rows, columns]
        scale_shape = [EP_WORLD_SIZE, rows // MX_GROUP, columns]

        def unit_scale(shape=scale_shape, layer_idx=layer_idx):
            codes = torch.full(shape, 127, dtype=torch.uint8)
            if shared_only:
                for kb in range(shape[1] // 8):
                    codes[:, kb * 8 + 2, :] = 126 + (kb + layer_idx) % 3
            return pack_mx_b_scale(codes).view(torch.float8_e8m0fnu)

        def shared_weight(shape=shape, layer_idx=layer_idx):
            weight = torch.zeros(shape, dtype=torch.float32)
            for kb in range(shape[1] // 256):
                for sb in range(shape[2] // 32):
                    val = 0.125 * (((kb + (layer_idx + 2) * sb + layer_idx) % 7) + 1)
                    weight[:, kb * 256 + 2 * MX_GROUP, sb * 32 : (sb + 1) * 32] = val
            return weight.to(torch.float8_e4m3fn)

        specs.append(forward_routed_weight_spec("shared_" + layer, shape, torch.float8_e4m3fn, shared_weight if shared_only else 0, False,
                                                local_experts=N_LOCAL_EXPERTS))
        specs.append(TensorSpec("shared_" + layer + "_scale", scale_shape, torch.float8_e8m0fnu, init_value=unit_scale, resident="stacked"))
    specs.append(TensorSpec("routed_y", [EP_WORLD_SIZE, N_LOCAL_EXPERTS * RECV_MAX, D], torch.bfloat16, init_value=OUTPUT_SENTINEL))
    return specs


if __name__ == "__main__":
    from golden import run

    cases = ("bounds", "tails", "zero", "shared") if args.case == "all" else (args.case,)
    for case in cases:
        tail_rounds = (6 + N_LOCAL_EXPERTS - 1) // N_LOCAL_EXPERTS if case == "tails" else 1
        for tail_round in range(tail_rounds):
            print(f"Fused routed compute: case={case}, tail_round={tail_round}, ep={EP_WORLD_SIZE}, experts={N_LOCAL_EXPERTS}, stride={RECV_MAX}")
            result = run(
                a5_default_runtime="host_build_graph",
                fn=distributed_compute_test,
                specs=build_distributed_tensor_specs(case, tail_offset=tail_round * N_LOCAL_EXPERTS),
                golden_fn=golden_shared_compute if case == "shared" else golden_distributed_compute,
                golden_data=args.golden_data,
                save_data=args.save_data,
                compile_only=args.compile_only,
                runtime_dir=args.runtime_dir,
                config=dict(
                    dump_passes=args.dump_passes,
                    backend_type=args.backend_type,
                    execution_mode=args.execution_mode,
                    distributed_config=DistributedConfig(device_ids=device_ids, num_sub_workers=0),
                    enable_chip_swimlane=args.enable_chip_swimlane,
                ),
                rtol=1e-3,
                atol=1e-3,
                compare_fn={"routed_y": compare_distributed_compute},
            )
            if not result.passed:
                if result.error:
                    print(result.error)
                raise SystemExit(1)
            if args.compile_only or args.golden_data:
                break
        if args.compile_only or args.golden_data:
            break
