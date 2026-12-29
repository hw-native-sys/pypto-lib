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
    cases = ("all", "bounds", "tails", "zero", "full", "balanced", "shared", "native_w13")
    parser.add_argument("--case", choices=cases, default="all")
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
    if args.case == "native_w13" and (
        (args.ep, args.experts_per_rank) != (8, 48) or config.MOE_TOKENS not in (32, 48, 64)
    ):
        parser.error("native_w13 requires --ep 8 --experts-per-rank 48 and 32, 48 or 64 physical tokens")
    device_ids = list(range(args.ep)) if args.device is None else [int(value) for value in args.device.split(",")]
    if len(device_ids) != args.ep or len(set(device_ids)) != args.ep:
        parser.error("--device must name one distinct device per EP rank")


from config import FLASH as M
from config import EP_SIZE as EP_WORLD_SIZE, MOE_RECV_MAX as RECV_MAX
from config import MOE_TOKENS

from models.deepseek_v4_1_flash.mega_moe import (
    MEGAMOE_INCLUDES as SHARED_INCLUDES,
    H_SCALE as H_SCALE,
    K_SCALE as K_SCALE,
    MX_GROUP as MX_GROUP,
    MX_PACKED_LANE_COLS as MX_PACKED_LANE_COLS,
    MX_W1_PACKED_ROWS as MX_W1_PACKED_ROWS,
    MX_W2_PACKED_ROWS as MX_W2_PACKED_ROWS,
    MX_W3_PACKED_ROWS as MX_W3_PACKED_ROWS,
    OUTPUT_SENTINEL as OUTPUT_SENTINEL,
    FP4_PANEL_ROWS as FP4_PANEL_ROWS,
    SWIGLU_LIMIT as SWIGLU_LIMIT,
    ROUTED_DEQUANT_STD as ROUTED_DEQUANT_STD,
    _resident_weight as _resident_weight,
    prepare_routed_scale as prepare_routed_scale,
    pack_checkpoint_zn as pack_checkpoint_zn,
    use_packed_decode_weights as use_packed_decode_weights,
    forward_routed_weight_spec as forward_routed_weight_spec,
    golden_weight_views as golden_weight_views,
    workspace_layout as workspace_layout,
    workspace_bytes as workspace_bytes,
    compare_active_moe_rows as compare_active_moe_rows,
    compare_distributed_compute as compare_distributed_compute,
    gen_routed_mxfp4_weights as gen_routed_mxfp4_weights,
    golden_expert_routed as golden_expert_routed,
    build_tensor_specs as build_tensor_specs,
    compare_local_compute as compare_local_compute,
    golden_local_compute as golden_local_compute,
)


N_LOCAL_EXPERTS = args.experts_per_rank if __name__ == "__main__" else M.n_routed_experts // EP_WORLD_SIZE
D = M.hidden_size
TOPK = M.num_experts_per_tok
MOE_INTER = M.moe_intermediate_size


def _split_weight_zn(value, k, n):
    """Recover checkpoint ZN bytes from split FP4 experts one expert at a time."""
    tiles = value.reshape(-1, n // 256, k // 256, 128, 2, 128)
    result = torch.empty_like(value, memory_format=torch.contiguous_format).reshape(-1, k // 32, n, 16)
    for i, tile in enumerate(tiles):
        lo, hi = tile.unbind(-2)
        even = (lo & 15) | ((hi & 15) << 4)
        odd = (lo >> 4) | (hi & 240)
        raw = torch.stack((even, odd), dim=-1).reshape(n // 256, k // 256, 128, 256)
        raw = raw.permute(0, 3, 1, 2).reshape(n, k // 2)
        result[i].copy_(pack_checkpoint_zn(raw))
    return result


MEGAMOE_SOURCE = Path(__file__).parent / "kernels" / "megamoe.cpp"


MEGAMOE_INCLUDES = (MEGAMOE_SOURCE.parent, *SHARED_INCLUDES)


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
    native_w13_layer: pl.Scalar[pl.INDEX],
) -> None:
    ...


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
    native_w13_layer: pl.Scalar[pl.INDEX],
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
            workspace, output, num_tokens, prepared_rows, 0, native_w13_layer,
        )
    return ready


# A rank uploads one layer of resident MXFP4 weights for this case. Keep the
# Torch reference small by mapping its two experts to the first and last
# physical slots. All other cases keep the original split-bank ABI.
_NATIVE_CASE = __name__ == "__main__" and args.case == "native_w13"
_TEST_EXPERTS = 2 if _NATIVE_CASE else N_LOCAL_EXPERTS
_TEST_STRIDE = N_LOCAL_EXPERTS - 1 if _NATIVE_CASE else 1
_TEST_ROWS = MOE_TOKENS if _NATIVE_CASE else RECV_MAX
_TEST_LAYER = M.num_hidden_layers if _NATIVE_CASE else 0
_TEST_W1_ROWS = 2 * MX_W1_PACKED_ROWS if _NATIVE_CASE else MX_W1_PACKED_ROWS
_TEST_W3_EXPERTS = 2 if _NATIVE_CASE else N_LOCAL_EXPERTS
_TEST_W3_ROWS = 1 if _NATIVE_CASE else MX_W3_PACKED_ROWS


@pl.jit.extern(core_type="aiv", source=MEGAMOE_SOURCE.with_name("w13_fixture.cpp"), include_dirs=MEGAMOE_INCLUDES)
def _bind_test_w13(
    pair: pl.Tensor, headers: pl.Tensor, w2: pl.Tensor,
    gate: pl.Out[pl.Tensor], up: pl.Out[pl.Tensor], down: pl.Out[pl.Tensor],
) -> None:
    ...


def _native_test_weight_spec(name, shape, dtype, init):
    """Pack independent W1 and W3 goldens into a single native layer at upload."""
    from golden.spec import SparseZero, TensorSpec

    upload = [EP_WORLD_SIZE, N_LOCAL_EXPERTS * (shape[1] // _TEST_EXPERTS), *shape[2:]]
    if name == "routed_w1_packed":
        upload[2] = _TEST_W1_ROWS
    elif name == "routed_w3_packed":
        upload = [EP_WORLD_SIZE, 2, 1, MX_PACKED_LANE_COLS]

    def pack(tensors):
        if name == "routed_w3_packed":
            # Only relative offsets cross the host boundary. The binding task
            # fills in the local base once the pair is on the destination rank.
            header = torch.zeros(EP_WORLD_SIZE, 2, MX_PACKED_LANE_COLS // 8, dtype=torch.int64)
            header[:, 1, 0] = MOE_INTER * 16
            header[:, 0, 1] = 0x4453504B57313301
            header[:, 1, 1] = 0x4453504B57313303
            header[:, :, 2] = N_LOCAL_EXPERTS * D * MOE_INTER
            header[:, :, 3] = _TEST_LAYER - 1
            return header.view(torch.uint8).reshape(upload)

        if name == "routed_w1_packed":
            # Native layout is [expert, K/32, gate + up, 16] on each rank.
            gate = _split_weight_zn(tensors[name], D, MOE_INTER)
            up = _split_weight_zn(tensors["routed_w3_packed"], D, MOE_INTER)
            values = torch.cat((gate, up), dim=2)
        elif name == "routed_w2_packed":
            values = _split_weight_zn(tensors[name], MOE_INTER, D)
        else:
            values = _resident_weight(tensors, name, name.removesuffix("_packed"), _TEST_EXPERTS, shape)
        full = SparseZero(upload, dtype)()
        slots = full.view(torch.uint8).reshape(EP_WORLD_SIZE, N_LOCAL_EXPERTS, -1)
        slots[:, ::_TEST_STRIDE].copy_(values.view(torch.uint8).reshape(EP_WORLD_SIZE, _TEST_EXPERTS, -1))
        return full

    return TensorSpec(name, shape, dtype, init_value=init, resident="stacked", pack_for_upload=pack, upload_shape=upload)


@pl.jit(auto_scope=False)
def local_compute_test(
    normalized: pl.Tensor[[_TEST_EXPERTS, _TEST_ROWS, D], pl.BF16],
    recv_weights: pl.Tensor[[_TEST_EXPERTS, _TEST_ROWS], pl.FP32],
    recv_expert_count: pl.Tensor[[_TEST_EXPERTS, 1], pl.INT32],
    routed_w1_packed: pl.Tensor[[N_LOCAL_EXPERTS, _TEST_W1_ROWS, MX_PACKED_LANE_COLS], pl.UINT8],
    routed_w1_scale: pl.Tensor[[N_LOCAL_EXPERTS * K_SCALE, MOE_INTER], pl.FP8E8M0, pl.MX_B_NN],
    routed_w3_packed: pl.Tensor[[_TEST_W3_EXPERTS, _TEST_W3_ROWS, MX_PACKED_LANE_COLS], pl.UINT8],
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
    routed_y: pl.InOut[pl.Tensor[[_TEST_EXPERTS * _TEST_ROWS, D], pl.BF16]],
    rank: pl.Scalar[pl.INT32],
):
    """Validate expert rows through the production EP pipeline."""
    pl.system.set_outer_calendar_hash(0)
    recv_x_flat = pl.reshape(normalized, [_TEST_EXPERTS * _TEST_ROWS, D])
    indices = pl.create_tensor([MOE_TOKENS, TOPK], dtype=pl.INT32)
    route_weights = pl.create_tensor([MOE_TOKENS, TOPK], dtype=pl.FP32)
    output = pl.create_tensor([MOE_TOKENS, D], dtype=pl.BF16)
    completed = pl.array.create(1, pl.TASK_ID)
    completed[0] = pl.system.task_dummy(deps=[])
    if _NATIVE_CASE:
        gate = pl.create_tensor([N_LOCAL_EXPERTS, 1, MX_PACKED_LANE_COLS], dtype=pl.UINT8)
        up = pl.create_tensor([N_LOCAL_EXPERTS, 1, MX_PACKED_LANE_COLS], dtype=pl.UINT8)
        down = pl.create_tensor([N_LOCAL_EXPERTS, 1, MX_PACKED_LANE_COLS], dtype=pl.UINT8)
        with pl.spmd(1, name_hint="bind_test_w13"):
            _bind_test_w13(routed_w1_packed, routed_w3_packed, routed_w2_packed, gate, up, down)
    else:
        gate = routed_w1_packed
        up = routed_w3_packed
        down = routed_w2_packed
    peer = (rank + 1) % EP_WORLD_SIZE
    for expert in pl.range(_TEST_EXPERTS):
        count = pl.read(recv_expert_count, [expert, 0])
        for begin in pl.range(0, _TEST_ROWS, MOE_TOKENS):
            active = pl.max(0, pl.min(MOE_TOKENS, count - begin))
            source_row = expert * _TEST_ROWS + begin
            source = pl.slice(recv_x_flat, [MOE_TOKENS, D], [source_row, 0])
            with pl.spmd(1, name_hint="expert_test_routes", deps=[completed[0]]):
                writer = pl.tile.get_block_idx()
                for row in pl.range(writer, MOE_TOKENS):
                    for slot in pl.range(TOPK):
                        index = pl.cast(-1, pl.INT32)
                        weight = pl.cast(0.0, pl.FP32)
                        if row < active and slot == 0:
                            index = pl.cast(peer * N_LOCAL_EXPERTS + expert * _TEST_STRIDE, pl.INT32)
                            weight = pl.read(recv_weights, [expert, begin + row])
                        pl.write(indices, [row, slot], index)
                        pl.write(route_weights, [row, slot], weight)
            down_ready = megamoe(
                indices, source, route_weights, output,
                gate, routed_w1_scale, up, routed_w3_scale,
                down, routed_w2_scale,
                shared_w1, shared_w1_scale, shared_w3, shared_w3_scale, shared_w2, shared_w2_scale,
                workspace, active, prepared_input=False, native_w13_layer=_TEST_LAYER,
            )
            copy_workers = pl.max(1, pl.min((active + 1) // 2, pl.system.available_aiv_count()))
            with pl.spmd(copy_workers, name_hint="ffn_copy", deps=[down_ready]) as copied:
                core = pl.tile.get_block_idx()
                for work in pl.range(core, (active + 1) // 2, copy_workers):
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
    normalized: pl.Tensor[[EP_WORLD_SIZE, _TEST_EXPERTS, _TEST_ROWS, D], pl.BF16],
    recv_weights: pl.Tensor[[EP_WORLD_SIZE, _TEST_EXPERTS, _TEST_ROWS], pl.FP32],
    recv_expert_count: pl.Tensor[[EP_WORLD_SIZE, _TEST_EXPERTS, 1], pl.INT32],
    routed_w1_packed: pl.Array[EP_WORLD_SIZE, pl.Tensor[[N_LOCAL_EXPERTS, _TEST_W1_ROWS, MX_PACKED_LANE_COLS], pl.UINT8]],
    routed_w1_scale: pl.Array[EP_WORLD_SIZE, pl.Tensor[[N_LOCAL_EXPERTS * K_SCALE, MOE_INTER], pl.FP8E8M0]],
    routed_w3_packed: pl.Array[EP_WORLD_SIZE, pl.Tensor[[_TEST_W3_EXPERTS, _TEST_W3_ROWS, MX_PACKED_LANE_COLS], pl.UINT8]],
    routed_w3_scale: pl.Array[EP_WORLD_SIZE, pl.Tensor[[N_LOCAL_EXPERTS * K_SCALE, MOE_INTER], pl.FP8E8M0]],
    routed_w2_packed: pl.Array[EP_WORLD_SIZE, pl.Tensor[[N_LOCAL_EXPERTS, MX_W2_PACKED_ROWS, MX_PACKED_LANE_COLS], pl.UINT8]],
    routed_w2_scale: pl.Array[EP_WORLD_SIZE, pl.Tensor[[N_LOCAL_EXPERTS * H_SCALE, D], pl.FP8E8M0]],
    shared_w1: pl.Array[EP_WORLD_SIZE, pl.Tensor[[D, MOE_INTER], pl.FP8E4M3FN]],
    shared_w1_scale: pl.Array[EP_WORLD_SIZE, pl.Tensor[[K_SCALE, MOE_INTER], pl.FP8E8M0]],
    shared_w3: pl.Array[EP_WORLD_SIZE, pl.Tensor[[D, MOE_INTER], pl.FP8E4M3FN]],
    shared_w3_scale: pl.Array[EP_WORLD_SIZE, pl.Tensor[[K_SCALE, MOE_INTER], pl.FP8E8M0]],
    shared_w2: pl.Array[EP_WORLD_SIZE, pl.Tensor[[MOE_INTER, D], pl.FP8E4M3FN]],
    shared_w2_scale: pl.Array[EP_WORLD_SIZE, pl.Tensor[[H_SCALE, D], pl.FP8E8M0]],
    routed_y: pl.InOut[pl.Tensor[[EP_WORLD_SIZE, _TEST_EXPERTS * _TEST_ROWS, D], pl.BF16]],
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


def golden_distributed_compute(tensors):
    """Apply the unchanged guarded expert golden to every source rank."""
    from quant import pack_mx_a_scale, quantize_mxfp8_upward_e8m0

    for rank in range(EP_WORLD_SIZE):
        local = golden_weight_views({name: value[rank] for name, value in tensors.items()})
        payload, codes = quantize_mxfp8_upward_e8m0(local["normalized"].reshape(-1, D).float())
        local["recv_x"] = payload.reshape(_TEST_EXPERTS, _TEST_ROWS, D)
        local["recv_mx_scale"] = pack_mx_a_scale(codes).reshape(1, -1)
        golden_local_compute(local)


def golden_expert_shared(tensors):
    """Reference for MXFP8 W1/W3, SwiGLU requantization, and MXFP8 W2."""
    import torch.nn.functional as F

    from quant import unpack_mx_scale_codes as decode_e8m0_codes, quantize_mxfp8_upward_e8m0 as host_quant_mxfp8
    from gemm import golden_gemm_mxfp8_to_fp32_dequantized as matmul_mx_golden

    rows = tensors["sh"].shape[0]
    x_fp8 = tensors["x_local"][:rows]
    x_scale = decode_e8m0_codes(
        tensors["x_local_scale"].reshape(-1, K_SCALE), side="a",
    )[:rows]
    w1_fp8 = tensors["shared_w1"]
    w1_scale = decode_e8m0_codes(tensors["shared_w1_scale"], side="b")
    w3_fp8 = tensors["shared_w3"]
    w3_scale = decode_e8m0_codes(tensors["shared_w3_scale"], side="b")
    w2_fp8 = tensors["shared_w2"]
    w2_scale = decode_e8m0_codes(tensors["shared_w2_scale"], side="b")

    # Align A5 products before BF16 rounding. One rounding difference in
    # the gate or up projection can change the FP8 input to every W2 column.
    sh_gate = matmul_mx_golden(x_fp8, x_scale, w1_fp8, w1_scale, align_products=True).bfloat16().float()
    sh_up = matmul_mx_golden(x_fp8, x_scale, w3_fp8, w3_scale, align_products=True).bfloat16().float()
    if SWIGLU_LIMIT > 0:
        sh_gate = sh_gate.clamp(max=SWIGLU_LIMIT)
        sh_up = sh_up.clamp(-SWIGLU_LIMIT, SWIGLU_LIMIT)
    sh_h = F.silu(sh_gate) * sh_up
    sh_h_fp8, sh_h_scale = host_quant_mxfp8(sh_h)
    sh = matmul_mx_golden(sh_h_fp8, sh_h_scale, w2_fp8, w2_scale, align_products=True)

    tensors["sh"][:] = sh.to(torch.bfloat16)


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


def build_distributed_tensor_specs(case="bounds", *, tail_offset=0):
    """Build independent peer inputs, replicated expert weights, and neutral shared weights."""
    from golden import TensorSpec

    from quant import pack_mx_b_scale

    shared_only = case == "shared"
    # Both native experts must contribute, with one partial and one complete
    # 16-row tile. Other cases preserve the rank-dependent receive counts.
    workload = "zero" if shared_only else case
    local_specs = [
        build_tensor_specs("tails" if _NATIVE_CASE else workload, tail_offset=0 if _NATIVE_CASE else tail_offset + rank,
                           seed=20261028 + rank, local_experts=_TEST_EXPERTS)
        for rank in range(EP_WORLD_SIZE)
    ]

    def normalized():
        rows = []
        for rank in range(EP_WORLD_SIZE):
            g = torch.Generator().manual_seed(20261028 + rank)
            x = torch.randn(_TEST_EXPERTS, _TEST_ROWS, D, dtype=torch.bfloat16, generator=g)
            counts = next(s for s in local_specs[rank] if s.name == "recv_expert_count").create_tensor()
            for e, count in enumerate(counts.flatten().tolist()):
                x[e, count:] = float("nan")
            rows.append(x)
        return torch.stack(rows)

    def shared_normalized():
        x = torch.zeros(EP_WORLD_SIZE, _TEST_EXPERTS, _TEST_ROWS, D, dtype=torch.bfloat16)
        blocks = torch.arange(D // 256, dtype=torch.float32)
        panel_values = (0.5 + 0.125 * (blocks % 5)).to(torch.bfloat16).repeat_interleave(256)
        for rank in range(EP_WORLD_SIZE):
            x[rank, 0, 0] = torch.roll(panel_values, shifts=rank * 256)
        return x

    specs = [TensorSpec("normalized", [EP_WORLD_SIZE, _TEST_EXPERTS, _TEST_ROWS, D], torch.bfloat16,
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
        if _NATIVE_CASE and local.name == "recv_weights":
            specs.append(TensorSpec(local.name, [EP_WORLD_SIZE, _TEST_EXPERTS, _TEST_ROWS], local.dtype, init_value=1))
        elif _NATIVE_CASE and resident:
            specs.append(_native_test_weight_spec(local.name, shape, local.dtype, init))
        elif local.name.startswith("routed_"):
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
    specs.append(TensorSpec("routed_y", [EP_WORLD_SIZE, _TEST_EXPERTS * _TEST_ROWS, D], torch.bfloat16, init_value=OUTPUT_SENTINEL))
    return specs


if __name__ == "__main__":
    from golden import run

    cases = ("bounds", "tails", "zero", "shared") if args.case == "all" else (args.case,)
    for case in cases:
        tail_rounds = (6 + N_LOCAL_EXPERTS - 1) // N_LOCAL_EXPERTS if case == "tails" else 1
        for tail_round in range(tail_rounds):
            shape = f"ep={EP_WORLD_SIZE}, experts={N_LOCAL_EXPERTS}, stride={_TEST_ROWS}"
            print(f"Fused routed compute: case={case}, tail_round={tail_round}, {shape}")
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
