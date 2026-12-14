# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: no-sim
"""Qwen3.8-27B prefill Gated DeltaNet with reusable convolution and recurrent state."""
from functools import cache, partial
from math import gcd, isfinite
from pathlib import Path

import pypto.language as pl

from models.qwen3_8_27b import (
    gated_rmsnorm, gdn_layer, in_proj_ab, in_proj_qkv, in_proj_z, out_proj,
    qk_norm_gate, quant_x as quant_x_op, short_conv, solve_tril, utils,
)
from models.qwen3_8_27b.chunk_h import FSTATE_DYN
from models.qwen3_8_27b.chunk_cumsum import CHUNK_TILE
from models.qwen3_8_27b.config import GDN_QUANT, QWEN3_8_27B
from models.qwen3_8_27b.utils import _check, _report

# model config
C = QWEN3_8_27B.hidden_size                 # the residual stream
CQKV = QWEN3_8_27B.qkv_width                # what in_proj_qkv writes
CV = QWEN3_8_27B.value_width                # what in_proj_z writes, out_proj reads
H = QWEN3_8_27B.linear_num_value_heads
HG = QWEN3_8_27B.linear_num_key_heads
D = QWEN3_8_27B.linear_value_head_dim
KCONV = QWEN3_8_27B.linear_conv_kernel_dim  # convolution taps
# The token multiple a packed total fills whole: `in_proj_qkv` keeps its patch at any
# shape, so its `M_TILE * M_GROUP` is the floor. `in_proj_z`'s group adapts, so it does
# not raise this.
PACKED_SEQ_TILE = in_proj_qkv.M_TILE * in_proj_qkv.M_GROUP
# validation
DEFAULT_TEST_SEQ_LEN = 512
DEFAULT_CASES = (PACKED_SEQ_TILE, 2 * PACKED_SEQ_TILE)
# The one-layer contract `loader_block_weights` prepares against: everything the block
# reads keeps the model's dimensions, and the two the text contract carries but the
# block never reads shrink to their smallest legal widths.
FIXTURE_VOCAB = 32
FIXTURE_INTERMEDIATE = 128

# At T = 8192 the block holds about 1.3 GB of intermediates at once: 0.6 GB
# inside the delta rule, and the projections, the convolution's three outputs
# and the quantised hand-offs on top. `gdn_layer` needs 1 GiB for its 0.6 GB,
# so this follows the same ratio, rounded up: the runtime takes powers of two
# only. Under the default 256 MiB per ring the layer alone fails with
# orch_error_code=2 HEAP_RING_DEADLOCK.
BLOCK_RING_HEAP = 4 * 1024 * 1024 * 1024

# tiling
HALO_TILE = 1024        # channels per block of the zero fill above the projection



def run_config(backend_type: str = "a2a3", sim: bool = False, device: int = 0, swimlane: int = 0,
               *, t: int = DEFAULT_TEST_SEQ_LEN) -> dict:
    config = dict(backend_type=backend_type, execution_mode=sim, device_id=device, enable_chip_swimlane=swimlane)
    if t > DEFAULT_TEST_SEQ_LEN:
        config["ring_heap"] = BLOCK_RING_HEAP
    return config


def build_kernel(t: int = DEFAULT_TEST_SEQ_LEN, h: int = H, hg: int = HG, d: int = D, chunk: int = CHUNK_TILE,
                 inline: bool = False):
    """The block at one shape, composing fourteen operators as inlined callees."""
    c, cqkv, cv, k = C, CQKV, CV, KCONV
    key_width = hg * d

    op_quant = quant_x_op.gdn_quant_x
    op_ab = in_proj_ab.gdn_in_proj_ab
    op_gate = qk_norm_gate.gdn_qk_norm_gate
    op_norm = gated_rmsnorm.gdn_gated_rmsnorm_bf16
    op_qkv = in_proj_qkv.build_kernel(t=t, inline=True, row_off=k - 1)
    z_m_group = gcd(t // in_proj_z.M_TILE, in_proj_z.M_GROUP)
    op_z = in_proj_z.build_kernel(t=t, m_group=z_m_group, inline=True)
    conv = dict(t=t, c=cqkv, k=k, inline=True)
    op_layer = gdn_layer.build_kernel(rows=1, inline=True)
    op_conv_q = short_conv.build_kernel(**conv, c_off=0, c_out=key_width,
                                        out_heads=hg, name="conv_q")
    op_conv_k = short_conv.build_kernel(**conv, c_off=key_width, c_out=key_width,
                                        out_heads=hg, name="conv_k")
    op_conv_v = short_conv.build_kernel(**conv, c_off=2 * key_width, c_out=h * d,
                                        out_heads=h, out_dtype=pl.FP16, name="conv_v")
    op_out = out_proj.build_kernel(t, cv, c, inline=True)
    op_state = short_conv.build_state_kernel(t=t, c=cqkv, k=k, inline=True)

    @(pl.jit.inline if inline else pl.jit)
    def gdn_block(
        x: pl.Tensor[[t, c], pl.BF16],
        w_qkv: pl.Tensor[[cqkv, c], pl.INT8],
        w_qkv_scale: pl.Tensor[[cqkv], pl.FP32],
        w_z: pl.Tensor[[cv, c], pl.INT8],
        w_z_scale: pl.Tensor[[cv], pl.FP32],
        w_ab: pl.Tensor[[2 * h, c], pl.BF16],
        conv_w: pl.Tensor[[k, cqkv], pl.FP32],
        a_log: pl.Tensor[[h], pl.BF16],
        dt_bias: pl.Tensor[[h], pl.BF16],
        norm_w: pl.Tensor[[d], pl.BF16],
        w_out: pl.Tensor[[c, cv], pl.BF16],
        tril: pl.Tensor[[chunk, chunk], pl.FP32],
        mask_strict: pl.Tensor[[chunk, chunk], pl.FP32],
        eye: pl.Tensor[[chunk, chunk], pl.FP16],
        m_diag: pl.Tensor[[chunk, chunk], pl.FP16],
        m_low: pl.Tensor[[chunk, chunk], pl.FP16],
        row_base: pl.Tensor[[t], pl.INT32],
        state_rows: pl.Tensor[[1], pl.INT32],
        row_ends: pl.Tensor[[1], pl.INT32],
        conv_state: pl.InOut[pl.Tensor[[short_conv.CSTATE_DYN, k - 1, cqkv], pl.BF16]],
        final_state: pl.InOut[pl.Tensor[[FSTATE_DYN, h, d, d], pl.FP32]],
        out: pl.Out[pl.Tensor[[t, c], pl.BF16]],
    ):
        conv_state.bind_dynamic(0, short_conv.CSTATE_DYN)
        final_state.bind_dynamic(0, FSTATE_DYN)
        # One owner: the convolution halo and the recurrent hand-off share its pool row.
        state_row = pl.cast(pl.read(state_rows, [0]), pl.INDEX)
        x_q = pl.create_tensor([t, c], dtype=pl.INT8)
        x_scale = pl.create_tensor([1, t], dtype=pl.FP32)
        op_quant(x, x_q, x_scale)

        # The convolution's first window reads the previous chunk's K-1 projected
        # tokens from the same pool decode consumes. New sequences own a zero row.
        qkv_pad = pl.create_tensor([t + k - 1, cqkv], dtype=pl.BF16)
        cs = pl.reshape(conv_state, [pl.tensor.dim(conv_state, 0) * (k - 1), cqkv])
        cs_row = state_row * (k - 1)
        for blk in pl.spmd(cqkv // HALO_TILE, name_hint="conv_halo"):
            c0 = blk * HALO_TILE
            qkv_pad[0 : k - 1, c0 : c0 + HALO_TILE] = cs[
                cs_row : cs_row + k - 1, c0 : c0 + HALO_TILE]
        op_qkv(x_q, x_scale, w_qkv, w_qkv_scale, qkv_pad)
        op_state(qkv_pad, state_row, conv_state)

        z = pl.create_tensor([t, cv], dtype=pl.BF16)
        op_z(x_q, x_scale, w_z, w_z_scale, z)

        a_proj = pl.create_tensor([t, h], dtype=pl.BF16)
        b_proj = pl.create_tensor([t, h], dtype=pl.BF16)
        op_ab(x, w_ab, a_proj, b_proj)

        q_conv = pl.create_tensor([t, hg, d], dtype=pl.BF16)
        k_conv = pl.create_tensor([t, hg, d], dtype=pl.BF16)
        v_conv = pl.create_tensor([t, h, d], dtype=pl.FP16)
        op_conv_q(qkv_pad, conv_w, row_base, q_conv)
        op_conv_k(qkv_pad, conv_w, row_base, k_conv)
        op_conv_v(qkv_pad, conv_w, row_base, v_conv)

        q_n = pl.create_tensor([t, hg, d], dtype=pl.FP16)
        k_n = pl.create_tensor([t, hg, d], dtype=pl.FP16)
        beta = pl.create_tensor([h, t], dtype=pl.FP32)
        g = pl.create_tensor([t, h], dtype=pl.FP32)
        op_gate(q_conv, k_conv, a_proj, b_proj, a_log, dt_bias, q_n, k_n, beta, g)

        o = pl.create_tensor([t, h, d], dtype=pl.FP16)
        op_layer(q_n, k_n, v_conv, g, beta, tril, mask_strict, eye,
                 m_diag, m_low, row_base, state_rows, row_ends, final_state, o)

        y = pl.create_tensor([t, cv], dtype=pl.BF16)
        op_norm(o, z, norm_w, y)

        op_out(y, w_out, out)
        return conv_state, final_state, out

    return gdn_block


def build_packed_kernel(t: int, rows: int, chunk: int = CHUNK_TILE, inline: bool = False, *, config=QWEN3_8_27B):
    """Full GDN block with separate convolution and recurrent cache owners per row."""
    if t % PACKED_SEQ_TILE or rows < 1 or rows > t // 256:
        raise ValueError(f"packed GDN block needs a {PACKED_SEQ_TILE}-token total and "
                         "complete 256-token rows")
    c, cqkv, cv, k = config.hidden_size, config.qkv_width, config.value_width, config.linear_conv_kernel_dim
    H, HG = config.linear_num_value_heads, config.linear_num_key_heads
    op_quant = quant_x_op.build_kernel(hidden=c, inline=True)
    op_ab = in_proj_ab.build_kernel(hidden=c, heads=H, inline=True)
    op_gate = qk_norm_gate.build_kernel(heads=H, key_heads=HG, inline=True)
    op_norm = gated_rmsnorm.build_bf16_kernel(H, inline=True)
    op_qkv = in_proj_qkv.build_kernel(t=t, k=c, n=cqkv, inline=True, row_off=k - 1)
    # `in_proj_z` walks a wider patch, so its group comes down to what the shape fills --
    # the same adaptation the unpacked builder above makes.
    z_m_group = gcd(t // in_proj_z.M_TILE, in_proj_z.M_GROUP)
    op_z = in_proj_z.build_kernel(t=t, k=c, n=cv, m_group=z_m_group, inline=True)
    conv = dict(t=t, c=cqkv, k=k, inline=True)
    op_conv_q = short_conv.build_packed_kernel(**conv, rows=rows, c_off=0, c_out=HG * D,
                                               out_heads=HG, name="conv_q_packed")
    op_conv_k = short_conv.build_packed_kernel(**conv, rows=rows, c_off=HG * D,
                                               c_out=HG * D, out_heads=HG,
                                               name="conv_k_packed")
    op_conv_v = short_conv.build_packed_kernel(**conv, rows=rows, c_off=2 * HG * D,
                                               c_out=H * D, out_heads=H,
                                               out_dtype=pl.FP16, name="conv_v_packed")
    op_state = short_conv.build_packed_state_swap_kernel(t=t, rows=rows, c=cqkv, k=k,
                                                          inline=True)
    op_layer = gdn_layer.build_kernel(rows=rows, heads=H, key_heads=HG, inline=True)
    op_out = out_proj.build_kernel(t, cv, c, inline=True)

    @(pl.jit.inline if inline else pl.jit)
    def gdn_block_packed(
        x: pl.Tensor[[t, c], pl.BF16],
        w_qkv: pl.Tensor[[cqkv, c], pl.INT8],
        w_qkv_scale: pl.Tensor[[cqkv], pl.FP32],
        w_z: pl.Tensor[[cv, c], pl.INT8],
        w_z_scale: pl.Tensor[[cv], pl.FP32],
        w_ab: pl.Tensor[[2 * H, c], pl.BF16],
        conv_w: pl.Tensor[[k, cqkv], pl.FP32],
        a_log: pl.Tensor[[H], pl.BF16],
        dt_bias: pl.Tensor[[H], pl.BF16],
        norm_w: pl.Tensor[[D], pl.BF16],
        w_out: pl.Tensor[[c, cv], pl.BF16],
        tril: pl.Tensor[[chunk, chunk], pl.FP32],
        mask_strict: pl.Tensor[[chunk, chunk], pl.FP32],
        eye: pl.Tensor[[chunk, chunk], pl.FP16],
        m_diag: pl.Tensor[[chunk, chunk], pl.FP16],
        m_low: pl.Tensor[[chunk, chunk], pl.FP16],
        row_base: pl.Tensor[[t], pl.INT32],
        row_owner: pl.Tensor[[t], pl.INT32],
        row_ends: pl.Tensor[[rows], pl.INT32],
        state_rows: pl.Tensor[[rows], pl.INT32],
        conv_state: pl.InOut[pl.Tensor[[short_conv.CSTATE_DYN, k - 1, cqkv], pl.BF16]],
        final_state: pl.InOut[pl.Tensor[[FSTATE_DYN, H, D, D], pl.FP32]],
        out: pl.Out[pl.Tensor[[t, c], pl.BF16]],
    ):
        conv_state.bind_dynamic(0, short_conv.CSTATE_DYN)
        final_state.bind_dynamic(0, FSTATE_DYN)
        x_q = pl.create_tensor([t, c], dtype=pl.INT8)
        x_scale = pl.create_tensor([1, t], dtype=pl.FP32)
        op_quant(x, x_q, x_scale)
        qkv_pad = pl.create_tensor([t + k - 1, cqkv], dtype=pl.BF16)
        for blk in pl.spmd(cqkv // HALO_TILE, name_hint="conv_halo_packed"):
            c0 = blk * HALO_TILE
            qkv_pad[0 : k - 1, c0 : c0 + HALO_TILE] = pl.full(
                [k - 1, HALO_TILE], dtype=pl.BF16, value=0.0)
        op_qkv(x_q, x_scale, w_qkv, w_qkv_scale, qkv_pad)
        row_halos = pl.create_tensor([rows * (k - 1), cqkv], dtype=pl.BF16)
        op_state(qkv_pad, row_ends, state_rows, conv_state, row_halos)
        z = pl.create_tensor([t, cv], dtype=pl.BF16)
        op_z(x_q, x_scale, w_z, w_z_scale, z)
        a_proj = pl.create_tensor([t, H], dtype=pl.BF16)
        b_proj = pl.create_tensor([t, H], dtype=pl.BF16)
        op_ab(x, w_ab, a_proj, b_proj)
        q_conv = pl.create_tensor([t, HG, D], dtype=pl.BF16)
        k_conv = pl.create_tensor([t, HG, D], dtype=pl.BF16)
        v_conv = pl.create_tensor([t, H, D], dtype=pl.FP16)
        op_conv_q(qkv_pad, conv_w, row_base, row_owner, row_halos, q_conv)
        op_conv_k(qkv_pad, conv_w, row_base, row_owner, row_halos, k_conv)
        op_conv_v(qkv_pad, conv_w, row_base, row_owner, row_halos, v_conv)
        q_n = pl.create_tensor([t, HG, D], dtype=pl.FP16)
        k_n = pl.create_tensor([t, HG, D], dtype=pl.FP16)
        beta = pl.create_tensor([H, t], dtype=pl.FP32)
        g = pl.create_tensor([t, H], dtype=pl.FP32)
        op_gate(q_conv, k_conv, a_proj, b_proj, a_log, dt_bias, q_n, k_n, beta, g)
        o = pl.create_tensor([t, H, D], dtype=pl.FP16)
        op_layer(q_n, k_n, v_conv, g, beta, tril, mask_strict, eye,
                 m_diag, m_low, row_base, state_rows, row_ends, final_state, o)
        y = pl.create_tensor([t, cv], dtype=pl.BF16)
        op_norm(o, z, norm_w, y)
        op_out(y, w_out, out)
        return conv_state, final_state, out

    return gdn_block_packed


def _cache_pools(resume: bool, config=QWEN3_8_27B):
    """The decode pools with one owned row; new sequences start at zero."""
    import torch

    conv_shape = (config.linear_conv_kernel_dim - 1, config.qkv_width)
    d = config.linear_value_head_dim
    state_shape = (config.linear_num_value_heads, d, d)
    conv = torch.full((4, *conv_shape), -99.0, dtype=torch.bfloat16)
    state = torch.full((4, *state_shape), -1.0, dtype=torch.float32)
    if resume:
        gen = torch.Generator().manual_seed(91)
        conv[2] = (torch.randn(conv_shape, generator=gen) * 0.1).to(torch.bfloat16)
        state[2] = torch.randn(state_shape, generator=gen) * 0.02
    else:
        conv[2] = 0.0
        state[2] = 0.0
    return conv, state


def loader_block_weights() -> dict:
    """The block's weights as the published checkpoint loader hands them over.

    Draws the layer `load_weights` would have drawn, puts the two quantized
    projections in ModelSlim's own INT8 recipe and leaves everything else
    checkpoint-native, then runs it through the loader's own per-tensor preparation:
    the contract's dtype and shape validation, the symmetric zero-offset drop and the
    `[out, 1] -> [out]` scale flattening. What the kernel receives is what a real load
    produces, and the golden beside it stays `reference.block` on CPU.

    No checkpoint is written and the safetensors package is not needed: the file
    format -- the index, the shard headers, the revision stamp -- is the host's to
    cover, and `weights.py`'s loader checks own it. What is covered here instead is
    the one thing a host check cannot reach, the prepared tensors arriving at a
    kernel.

    The contract is cut to one layer because it names the tensors: a single Gated
    DeltaNet layer, with the vocabulary and MLP at their smallest legal widths. Every
    dimension the block reads stays the model's own.
    """
    import dataclasses

    import torch

    from models.qwen3_8_27b import reference
    from models.qwen3_8_27b.contract import make_text_contract
    from models.qwen3_8_27b.weights import modelslim_quantize_rows, prepare_memory_tensors

    config = dataclasses.replace(QWEN3_8_27B, name="Qwen3.8-27B-one-gdn-layer",
                                 num_hidden_layers=1, vocab_size=FIXTURE_VOCAB,
                                 intermediate_size=FIXTURE_INTERMEDIATE)
    contract = make_text_contract(config)
    prefix = "model.language_model.layers.0.linear_attn."
    supplied = {}
    for name, value in reference.make_block_weights(QWEN3_8_27B).items():
        if name not in GDN_QUANT.weights:
            supplied[prefix + name] = value
            continue
        module = prefix + name.removesuffix(".weight")
        quantized, scale, offset = modelslim_quantize_rows(value)
        supplied[module + ".weight"] = quantized
        supplied[module + ".weight_scale"] = scale
        supplied[module + ".weight_offset"] = offset

    prepared = prepare_memory_tensors(supplied, contract=contract)
    layer = {name.removeprefix(prefix): tensor for name, tensor in prepared.items()}

    # The form the kernel takes, checked on what the loader returned rather than on the
    # specs: `reference.quantize_weights` flattens a scale on its way to the spec, so a
    # loader that stopped flattening its own would reach the kernel unnoticed.
    for name in GDN_QUANT.weights:
        module = name.removesuffix(".weight")
        scale = layer[f"{module}.weight_scale"]
        if scale.dtype != torch.float32 or tuple(scale.shape) != (layer[name].shape[0],):
            raise RuntimeError(f"{module}.weight_scale arrived as {tuple(scale.shape)} "
                               f"{scale.dtype}; the kernel takes one FP32 scale per output row")
        if f"{module}.weight_offset" in layer:
            raise RuntimeError(f"{module}.weight_offset reached the kernel; the symmetric "
                               "offset is validated and dropped by the loader")
    return layer


def build_tensor_specs(t: int = DEFAULT_TEST_SEQ_LEN, h: int | None = None, hg: int = HG, d: int | None = None,
                       chunk: int = CHUNK_TILE, weights: str | None = None,
                       resume: bool = False, checkpoint: bool = False, *, config=QWEN3_8_27B):
    """Every weight the block reads, plus the delta rule's three constants."""
    import torch
    from golden import TensorSpec

    from models.qwen3_8_27b import reference
    from models.qwen3_8_27b.weights import load_weights, stacked_ab_weight

    c, cqkv, cv, k = config.hidden_size, config.qkv_width, config.value_width, config.linear_conv_kernel_dim
    state_h, state_d = config.linear_num_value_heads, config.linear_value_head_dim
    h = state_h if h is None else h
    d = state_d if d is None else d

    @cache
    def block_weights():
        return loader_block_weights() if checkpoint else load_weights(config, weights)

    def projection(module: str):
        """One INT8 projection and its flat scales, whichever source drew the layer.

        `reference.quantize_weights` quantizes a floating-point weight and passes an
        already-quantized one through, so both weight sources meet here.
        """
        name = f"{module}.weight"

        @cache
        def load():
            layer = reference.quantize_weights(block_weights(), names=(name,))
            return layer[name], layer[f"{module}.weight_scale"]

        return (lambda: load()[0]), (lambda: load()[1])

    w_qkv, w_qkv_scale = projection("in_proj_qkv")
    w_z, w_z_scale = projection("in_proj_z")

    def stacked_ab():
        return stacked_ab_weight(block_weights())

    def taps():
        return block_weights()["conv1d.weight"].reshape(cqkv, k).t().contiguous().float()

    def param(name):
        return lambda: block_weights()[name].to(torch.bfloat16)

    def init_tril():
        return torch.tril(torch.ones(chunk, chunk, dtype=torch.float32))

    def init_mask_strict():
        rows = torch.arange(chunk)[:, None]
        cols = torch.arange(chunk)[None, :]
        return (rows > cols).float()

    return [
        TensorSpec("x", [t, c], torch.bfloat16, init_value=lambda: reference.make_block_inputs(t, config)),
        TensorSpec("w_qkv", [cqkv, c], torch.int8, init_value=w_qkv),
        TensorSpec("w_qkv_scale", [cqkv], torch.float32, init_value=w_qkv_scale),
        TensorSpec("w_z", [cv, c], torch.int8, init_value=w_z),
        TensorSpec("w_z_scale", [cv], torch.float32, init_value=w_z_scale),
        TensorSpec("w_ab", [2 * h, c], torch.bfloat16, init_value=stacked_ab),
        TensorSpec("conv_w", [k, cqkv], torch.float32, init_value=taps),
        TensorSpec("a_log", [h], torch.bfloat16, init_value=param("A_log")),
        TensorSpec("dt_bias", [h], torch.bfloat16, init_value=param("dt_bias")),
        TensorSpec("norm_w", [d], torch.bfloat16, init_value=param("norm.weight")),
        TensorSpec("w_out", [c, cv], torch.bfloat16, init_value=param("out_proj.weight")),
        TensorSpec("tril", [chunk, chunk], torch.float32, init_value=init_tril),
        TensorSpec("mask_strict", [chunk, chunk], torch.float32, init_value=init_mask_strict),
        TensorSpec("eye", [chunk, chunk], torch.float16,
                   init_value=lambda: solve_tril.eye_block(chunk)),
        TensorSpec("m_diag", [chunk, chunk], torch.float16,
                   init_value=lambda: solve_tril.blk_masks(chunk)[0]),
        TensorSpec("m_low", [chunk, chunk], torch.float16,
                   init_value=lambda: solve_tril.blk_masks(chunk)[1]),
        TensorSpec("row_base", [t], torch.int32, init_value=lambda: torch.zeros(t, dtype=torch.int32)),
        TensorSpec("state_rows", [1], torch.int32, init_value=lambda: torch.tensor([2], dtype=torch.int32)),
        TensorSpec("row_ends", [1], torch.int32, init_value=lambda: torch.tensor([t], dtype=torch.int32)),
        TensorSpec("conv_state", [4, k - 1, cqkv], torch.bfloat16,
                   init_value=lambda: _cache_pools(resume, config)[0]),
        TensorSpec("final_state", [4, state_h, state_d, state_d], torch.float32,
                   init_value=lambda: _cache_pools(resume, config)[1]),
        TensorSpec("out", [t, c], torch.bfloat16),
    ]


def block_weights(tensors):
    """The checkpoint-native weight dict `reference.block` reads, from the kernel's own.

    The int8 projections stay int8 with their scales beside them, which is the form
    `reference.weight` dequantises; `out_proj` is bf16 and carries no scale; `w_ab`'s
    halves split back into the two projections the spec concatenated; and `conv_w` turns
    back from the kernel's `[K, C]` to the checkpoint's `[C, 1, K]`.

    A composed caller needs this: its oracle has to read the same weights the device was
    given, not a second draw from the same source.
    """
    return {
        "in_proj_qkv.weight": tensors["w_qkv"],
        "in_proj_qkv.weight_scale": tensors["w_qkv_scale"],
        "in_proj_z.weight": tensors["w_z"],
        "in_proj_z.weight_scale": tensors["w_z_scale"],
        "out_proj.weight": tensors["w_out"],
        "in_proj_a.weight": tensors["w_ab"][:H],
        "in_proj_b.weight": tensors["w_ab"][H:],
        "conv1d.weight": tensors["conv_w"].t().contiguous().reshape(CQKV, 1, KCONV),
        "A_log": tensors["a_log"],
        "dt_bias": tensors["dt_bias"],
        "norm.weight": tensors["norm_w"],
    }


def _truth_weights(quantized, weights_path):
    """The floating-point layer behind the run's integers, and proof that it is that layer.

    Two recipes reach the kernel: `reference.quantize_rows` when the entry quantizes a
    floating-point layer itself, and ModelSlim's when the integers came out of a
    checkpoint. The truth weight is the same either way, so either match identifies the
    layer -- and the match is what rules out comparing against a weight the device was
    never given.
    """
    import torch

    from models.qwen3_8_27b import reference
    from models.qwen3_8_27b.weights import load_weights, modelslim_quantize_rows

    originals = load_weights(QWEN3_8_27B, weights_path)
    truth = quantized.copy()
    for name in GDN_QUANT.weights:
        weight = originals.get(name)
        if weight is None or not weight.is_floating_point():
            raise ValueError(f"quantization baseline requires the original floating-point weight {name}")
        scale_name = name.removesuffix(".weight") + ".weight_scale"
        kernel_q, kernel_scale = reference.quantize_rows(weight)
        slim_q, slim_scale, _ = modelslim_quantize_rows(weight)
        matched = (
            (torch.equal(kernel_q, quantized[name]) and torch.equal(kernel_scale, quantized[scale_name]))
            or (torch.equal(slim_q, quantized[name])
                and torch.equal(slim_scale.reshape(-1), quantized[scale_name]))
        )
        if not matched:
            raise ValueError(f"{name} differs from the run's weights and scales; use the original --weights")
        truth[name] = weight
    return truth


def _block_reference(inputs, weights, conv, state, *, quant: bool):
    from models.qwen3_8_27b import reference

    reference.host_torch_setup()
    chunk = inputs["tril"].shape[0]
    return reference.block(inputs["x"], weights, QWEN3_8_27B, chunk, quant_x=quant, quant_y=False,
                           conv_state=conv, state=state.transpose(-2, -1))


def golden_gdn_block(tensors):
    """Fill the golden output and cache rows from the supplied inputs."""
    row = int(tensors["state_rows"][0])
    state = _block_reference(tensors, block_weights(tensors), tensors["conv_state"][row],
                             tensors["final_state"][row], quant=True)
    tensors["out"].copy_(state["out"])
    tensors["conv_state"][row].copy_(state["conv_state_out"])
    tensors["final_state"][row].copy_(state["final_state"].transpose(-2, -1))


def build_packed_tensor_specs(t: int = 2048, starts: tuple[int, ...] = (0, 256),
                              state_rows: tuple[int, ...] = (1, 3),
                              pool_rows: int = 5, weights: str | None = None,
                              resume: bool = False, *, config=QWEN3_8_27B):
    import torch
    from golden import TensorSpec

    if (len(starts) != len(state_rows) or starts[0] != 0
            or t % PACKED_SEQ_TILE
            or any(start % 256 for start in starts)
            or any(b - a < 256 for a, b in zip(starts, starts[1:] + (t,)))
            or len(set(state_rows)) != len(state_rows)
            or any(row < 0 or row >= pool_rows for row in state_rows)):
        raise ValueError("packed GDN block needs complete rows and distinct cache owners")
    ends = starts[1:] + (t,)
    h, d = config.linear_num_value_heads, config.linear_value_head_dim
    conv_shape = (config.linear_conv_kernel_dim - 1, config.qkv_width)
    state_shape = (h, d, d)

    def pools():
        conv = torch.full((pool_rows, *conv_shape), -99.0, dtype=torch.bfloat16)
        final = torch.full((pool_rows, *state_shape), -1.0, dtype=torch.float32)
        for owner, row in enumerate(state_rows):
            gen = torch.Generator().manual_seed(91 + owner)
            if resume:
                conv[row] = (torch.randn(conv_shape, generator=gen) * 0.1).to(torch.bfloat16)
                final[row] = torch.randn(state_shape, generator=gen) * 0.02
            else:
                conv[row] = 0.0
                final[row] = 0.0
        return conv, final

    conv, final = pools()
    base = build_tensor_specs(t=t, weights=weights, resume=resume, config=config)
    row_base = torch.empty(t, dtype=torch.int32)
    row_owner = torch.empty(t, dtype=torch.int32)
    for owner, (start, end) in enumerate(zip(starts, ends)):
        row_base[start:end] = start
        row_owner[start:end] = owner
    # Compose by name: the single-request specs carry their own cache naming, and a
    # positional slice silently duplicates or drops one when that set changes.
    replaced = {"row_base", "row_owner", "row_ends", "state_rows", "conv_state", "final_state"}
    return [spec for spec in base if spec.name not in replaced and spec.name != "out"] + [
        TensorSpec("row_base", [t], torch.int32, init_value=lambda: row_base),
        TensorSpec("row_owner", [t], torch.int32, init_value=lambda: row_owner),
        TensorSpec("row_ends", [len(starts)], torch.int32,
                   init_value=lambda: torch.tensor(ends, dtype=torch.int32)),
        TensorSpec("state_rows", [len(starts)], torch.int32,
                   init_value=lambda: torch.tensor(state_rows, dtype=torch.int32)),
        TensorSpec("conv_state", list(conv.shape), torch.bfloat16, init_value=lambda: conv),
        TensorSpec("final_state", list(final.shape), torch.float32, init_value=lambda: final),
    ] + [spec for spec in base if spec.name == "out"]


_PACKED_TRUTH: dict[str, object] = {}


def golden_gdn_block_packed(tensors, *, weights_path=None):
    import torch

    from models.qwen3_8_27b import reference

    weights = block_weights(tensors)
    truth_weights = _truth_weights(weights, weights_path)
    ends = tensors["row_ends"].tolist()
    starts = [0] + ends[:-1]
    truth_out = torch.empty(tensors["out"].shape, dtype=torch.float64)
    truth_conv = {}
    truth_final = {}
    for owner, (start, end) in enumerate(zip(starts, ends)):
        row = int(tensors["state_rows"][owner])
        conv_in = tensors["conv_state"][row].clone()
        final_in = tensors["final_state"][row].clone()
        truth = reference.block(
            tensors["x"][start:end], truth_weights, QWEN3_8_27B, CHUNK_TILE,
            quant_x=False, quant_y=False, conv_state=conv_in,
            state=final_in.transpose(-2, -1))
        truth_out[start:end].copy_(truth["out"])
        truth_conv[row] = truth["conv_state_out"]
        truth_final[row] = truth["final_state"].transpose(-2, -1)
        st = reference.block(
            tensors["x"][start:end], weights, QWEN3_8_27B, CHUNK_TILE,
            quant_x=True, quant_y=False,
            conv_state=tensors["conv_state"][row],
            state=tensors["final_state"][row].transpose(-2, -1))
        tensors["out"][start:end].copy_(st["out"].to(torch.bfloat16))
        tensors["conv_state"][row].copy_(st["conv_state_out"])
        tensors["final_state"][row].copy_(st["final_state"].transpose(-2, -1))
    _PACKED_TRUTH.clear()
    _PACKED_TRUTH.update(out=truth_out, conv_state=truth_conv, final_state=truth_final)


def compare_packed_out(actual, expected, inputs=None, **_kwargs):
    if inputs is None or "out" not in _PACKED_TRUTH:
        return False, "packed GDN block needs its golden truth for both owners"
    ends = inputs["row_ends"].tolist()
    starts = [0] + ends[:-1]
    for owner, (start, end) in enumerate(zip(starts, ends)):
        truth = _PACKED_TRUTH["out"][start:end]
        fq = expected[start:end].double()
        dev = actual[start:end].double()
        floor = float((fq - truth).norm() / truth.norm())
        over = float((dev - truth).norm() / truth.norm()) / floor
        near = float((dev - fq).norm() / truth.norm()) / floor
        row_floor = float(((fq - truth).norm(dim=-1) / truth.norm(dim=-1)).max())
        row_over = float(((dev - truth).norm(dim=-1) / truth.norm(dim=-1)).max()) / row_floor
        row_near = float(((dev - fq).norm(dim=-1) / truth.norm(dim=-1)).max()) / row_floor
        if not (over <= MAX_OVER_FLOOR and row_over <= MAX_ROW_OVER_FLOOR
                and near <= MAX_VS_GOLDEN and row_near <= MAX_ROW_VS_GOLDEN):
            return False, (f"owner {owner}: truth {over:.6f}x floor, worst row "
                           f"{row_over:.3f}x; fake-quant {near:.3f}x, "
                           f"worst row {row_near:.3f}x")
    return True, "both packed GDN owners pass the quantization-floor gate"


def compare_packed_cache(name: str, state_rows: tuple[int, ...]):
    fill = -99.0 if name == "conv_state" else -1.0

    def compare(actual, expected, **_kwargs):
        if name not in _PACKED_TRUTH:
            return False, f"{name}: missing packed golden truth"
        for row in state_rows:
            dev = actual[row].double()
            fq = expected[row].double()
            truth = _PACKED_TRUTH[name][row].double()
            _, over, near, _, row_over, row_near = utils.floor_ratios(dev, fq, truth)
            if not (over <= 1.15 and row_over <= 1.25 and near <= 0.50 and row_near <= 0.75):
                return False, (f"{name} row {row}: truth {over:.3f}x floor, worst row "
                               f"{row_over:.3f}x; fake-quant {near:.3f}x, "
                               f"worst row {row_near:.3f}x")
        others = [row for row in range(actual.shape[0]) if row not in state_rows]
        if others and not bool((actual[others] == fill).all()):
            return False, f"{name}: unowned rows changed"
        return True, f"{name}: both owners pass; unowned rows untouched"

    return compare


MAX_OVER_FLOOR = 1.05
MAX_ROW_OVER_FLOOR = 1.25
MAX_VS_GOLDEN = 1.00
MAX_ROW_VS_GOLDEN = 1.50


def block_comparators(weights_path: str | None, resume: bool, golden_data: str | None):
    """Compare the saved golden and FP64 truth for the run's inputs and caches."""
    import torch

    @cache
    def initial_pools():
        if golden_data is None:
            return _cache_pools(resume)
        snapshot = Path(golden_data) / "in"
        conv = torch.load(snapshot / "conv_state.pt", weights_only=True)
        state = torch.load(snapshot / "final_state.pt", weights_only=True)
        return conv, state

    chains = None

    def references(inputs):
        nonlocal chains
        if chains is None:
            row = int(inputs["state_rows"][0])
            conv, state = initial_pools()
            quantized = block_weights(inputs)
            truth_weights = _truth_weights(quantized, weights_path)
            fq = _block_reference(inputs, quantized, conv[row], state[row], quant=True)
            truth = _block_reference(inputs, truth_weights, conv[row], state[row], quant=False)
            chains = fq, truth
        return chains

    def compare_out(actual, expected, *, inputs, **_kwargs):
        if actual.shape != expected.shape:
            return False, f"output shape {tuple(actual.shape)} != golden shape {tuple(expected.shape)}"
        try:
            fq, truth = references(inputs)
        except ValueError as err:
            return False, str(err)
        truth = truth["out"]
        dev = actual.double()

        def rel(a, b):
            return float((a - b).norm() / b.norm())

        def worst_row(a, b):
            return float(((a - b).norm(dim=-1) / b.norm(dim=-1)).max())

        floor, row_floor = rel(fq["out"], truth), worst_row(fq["out"], truth)
        if not (isfinite(floor) and floor > 0 and isfinite(row_floor) and row_floor > 0):
            return False, "quantization baseline requires finite, positive tensor and worst-row errors"
        over = rel(dev, truth) / floor
        row_over = worst_row(dev, truth) / row_floor
        near = rel(dev, expected.double()) / floor
        row_near = worst_row(dev, expected.double()) / row_floor
        ok = (over <= MAX_OVER_FLOOR and row_over <= MAX_ROW_OVER_FLOOR
              and near <= MAX_VS_GOLDEN and row_near <= MAX_ROW_VS_GOLDEN)
        detail = (f"out: truth {over:.3f}x floor, worst row {row_over:.3f}x; "
                  f"saved golden {near:.3f}x, worst row {row_near:.3f}x")
        return ok, "" if ok else detail

    def compare_cache(name, pool):
        def compare(actual, expected, *, inputs, **_kwargs):
            row = int(inputs["state_rows"][0])
            others = [r for r in range(actual.shape[0]) if r != row]
            if others and not torch.equal(actual[others], initial_pools()[pool][others]):
                return False, f"{name}: unowned rows changed"
            try:
                fq, truth = references(inputs)
            except ValueError as err:
                return False, str(err)
            key = "conv_state_out" if name == "conv_state" else "final_state"
            fq, truth = fq[key].double(), truth[key].double()
            if name == "final_state":
                fq, truth = fq.transpose(-2, -1), truth.transpose(-2, -1)
            dev = actual[row].double()
            err = dev - expected[row].double()
            floor = fq - truth

            def worst_row(x):
                return float(x.flatten(1).norm(dim=1).max())

            floor_norm, row_floor = float(floor.norm()), worst_row(floor)
            if not (isfinite(floor_norm) and floor_norm > 0 and isfinite(row_floor) and row_floor > 0):
                return False, f"{name}: quantization floor must be finite and positive"
            over = float((dev - truth).norm()) / floor_norm
            row_over = worst_row(dev - truth) / row_floor
            near = float(err.norm()) / floor_norm
            row_near = worst_row(err) / row_floor
            ok = over <= 1.15 and row_over <= 1.25 and near <= 0.50 and row_near <= 0.75
            detail = (f"{name}: truth {over:.3f}x floor, worst row {row_over:.3f}x; "
                      f"saved golden {near:.3f}x, worst row {row_near:.3f}x")
            return ok, "" if ok else detail

        return compare

    return {"out": compare_out, "conv_state": compare_cache("conv_state", 0),
            "final_state": compare_cache("final_state", 1)}



# ---------------------------------------------------------------------------
# Reference self-check: `reference.block` against the model's own `Qwen3_5GatedDeltaNet`.
#
# `reference.block` is what every kernel of this block is scored against, so it has to be
# right before anything rests on it. The check runs the `transformers` module on the same
# hidden states and weights and compares the two chains at every point a forward hook can
# reach: the four projections, the delta rule's output, the gated norm's output and the
# block's output.
#
# What "match" can mean here. Our chain is float64 end to end. The module, even with
# float64 parameters and inputs, computes the gate `g`, the whole delta rule and the
# norm's statistics in fp32 by its own code (`.float()` and `.to(torch.float32)` in
# `modeling_qwen3_5.py`), so the projections agree to float64 rounding and everything
# after the gate agrees to fp32 rounding. The gate sits just above that floor: dropping
# the qk-norm eps moves a real layer's output by 2.5e-6 and dropping `D ** -0.5` by 0.27,
# so it sits between the floor and the smallest mistake it is for.
#
# `--module-dtype bfloat16` runs the module the way the model is served; that number is
# reported, not gated. `--quant` adds the W8A8 ablation: nothing to gate there either,
# the numbers are the finding.
#
# Needs `transformers`, and runs the module's pure-torch path -- with `fla` or
# `causal_conv1d` installed the module would call those instead, and the check says so.
# ---------------------------------------------------------------------------

BLOCK_CHECK_SEQ = 1024      # the comparison is per-element, so a short sequence checks the same thing
BLOCK_CHECK_TOL = 1e-6

# Comparison points, in data-flow order: our key, the module's, and how ours is laid out
# to match. The module's z is `[T, H*D]` at the projection and `[T*H, D]` at the norm;
# ours is `[T, H, D]` throughout.
BLOCK_POINTS = (
    ("qkv", "in_proj_qkv", lambda st, t: st["qkv"]),
    ("z", "in_proj_z", lambda st, t: st["z"].reshape(t, -1)),
    ("a", "in_proj_a", lambda st, t: st["a_proj"]),
    ("b", "in_proj_b", lambda st, t: st["b_proj"]),
    ("o", "delta rule", lambda st, t: st["o"].reshape(-1, st["o"].shape[-1])),
    ("y", "norm", lambda st, t: st["y"].reshape(-1, st["y"].shape[-1])),
    ("out", "out_proj", lambda st, t: st["out"]),
)

# The W8A8 ablation: what is int8 in each variant. The second element names the weight set
# to quantise, or None for bf16.
QUANT_VARIANTS = (
    ("int8 weights only, activations exact", GDN_QUANT.weights, False, False),
    ("per-token int8 x only, weights exact", None, True, False),
    ("per-token int8 y only, weights exact", None, False, True),
    ("W8A8 -- the scheme", GDN_QUANT.weights, True, False),
    ("W8A8 with out_proj int8 too, which the checkpoint does not do",
     GDN_QUANT.weights + ("out_proj.weight",), True, True),
    ("W8A8 with in_proj_a/b int8 too",
     GDN_QUANT.weights + ("in_proj_a.weight", "in_proj_b.weight"), True, False),
)


def _block_module_forward(x, w, dtype):
    """`Qwen3_5GatedDeltaNet` on `x[None]`, with every comparison point captured."""
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5GatedDeltaNet

    import torch

    cfg = QWEN3_8_27B
    text_config = Qwen3_5TextConfig(
        hidden_size=cfg.hidden_size,
        num_hidden_layers=cfg.num_hidden_layers,
        rms_norm_eps=cfg.rms_norm_eps,
        hidden_act="silu",
        linear_num_value_heads=cfg.linear_num_value_heads,
        linear_num_key_heads=cfg.linear_num_key_heads,
        linear_key_head_dim=cfg.linear_key_head_dim,
        linear_value_head_dim=cfg.linear_value_head_dim,
        linear_conv_kernel_dim=cfg.linear_conv_kernel_dim,
        full_attention_interval=cfg.full_attention_interval,
    )
    module = Qwen3_5GatedDeltaNet(text_config, layer_idx=0)
    module.load_state_dict(w)
    module = module.to(dtype).eval()

    got = {}

    def keep(name):
        def hook(_mod, _inputs, output):
            got[name] = output.detach()[0]
        return hook

    def keep_norm(_mod, inputs, output):
        got["o"] = inputs[0].detach()
        got["y"] = output.detach()

    for name in ("qkv", "z", "a", "b"):
        getattr(module, "in_proj_" + name).register_forward_hook(keep(name))
    module.norm.register_forward_hook(keep_norm)
    with torch.no_grad():
        got["out"] = module(x[None].to(dtype))[0]
    return got


def _block_compare(ours, theirs):
    """Relative Frobenius distance and max absolute difference, in float64."""
    import torch

    a = ours.to(torch.float64)
    b = theirs.to(torch.float64)
    return float((a - b).norm() / b.norm()), float((a - b).abs().max())


def _block_quant_table(t, x, w, truth, bf16_out) -> None:
    """Every variant of the W8A8 scheme against the truth (and the bf16 module, if run)."""
    import time

    from models.qwen3_8_27b import reference

    print(f"\n[quant] W8A8 chain, T={t}: relative Frobenius against the float64 truth"
          + ("; last column against the bf16 module" if bf16_out is not None else ""))
    head = f"  {'variant':<42} {'o (delta rule)':>15} {'out':>10}"
    print(head + (f" {'out vs bf16':>12}" if bf16_out is not None else ""))
    for name, names, quant_x, quant_y in QUANT_VARIANTS:
        started = time.time()
        wq = reference.quantize_weights(w, names) if names else w
        st = reference.block(x, wq, QWEN3_8_27B, CHUNK_TILE, quant_x=quant_x, quant_y=quant_y)
        row = (f"  {name:<42} {_block_compare(st['o'], truth['o'])[0]:>15.3e} "
               f"{_block_compare(st['out'], truth['out'])[0]:>10.3e}")
        if bf16_out is not None:
            row += f" {_block_compare(st['out'], bf16_out)[0]:>12.3e}"
        print(row + f"   ({time.time() - started:.0f}s)")
    y = truth["y"].reshape(t, -1)
    by_channel = y.abs().amax(dim=0)
    by_token = y.abs().amax(dim=1)
    print(f"  y before out_proj: rms {float(y.pow(2).mean().sqrt()):.3g}; amax per channel "
          f"median {float(by_channel.median()):.3g}, max {float(by_channel.max()):.3g}; "
          f"amax per token median {float(by_token.median()):.3g} -- the per-token step is "
          f"amax/{GDN_QUANT.scale_max:g}")


def run_block_goldens(t: int = BLOCK_CHECK_SEQ, weights_path: str | None = None,
                          dtypes: tuple = (), seed: int = 42,
                      tol: float = BLOCK_CHECK_TOL, quant: bool = False) -> None:
    """`reference.block` against `Qwen3_5GatedDeltaNet` at every hookable point."""
    import importlib.util
    import time

    import torch

    from models.qwen3_8_27b import reference
    from models.qwen3_8_27b import weights as weights_mod

    if importlib.util.find_spec("transformers") is None:
        print("[gdn_block] SKIP: transformers is not installed; the block reference check "
              "compares against Qwen3_5GatedDeltaNet and has nothing to run without it")
        return
    for name in ("fla", "causal_conv1d", "kernels"):
        if importlib.util.find_spec(name) is not None:
            print(f"[gdn_block] warn: `{name}` is installed, so the module may not run its "
                  "pure-torch path and this compares against whatever it runs")

    if weights_path:
        w = weights_mod.load_weights(QWEN3_8_27B, weights_path)
        print(f"[gdn_block] block reference, real layer from {weights_path}")
    else:
        # Under the module's own init every chunk's decay underflows, so a random set never
        # carries state from one chunk to the next; a trained layer's `A_log` and `dt_bias`
        # keep `g` in a range where about a third of the chunks do.
        w = reference.make_block_weights(QWEN3_8_27B, seed)
        print(f"[gdn_block] block reference, random weights from the module's init, seed {seed}")

    x = reference.make_block_inputs(t, QWEN3_8_27B, seed)
    started = time.time()
    ours = reference.block(x, w, QWEN3_8_27B, CHUNK_TILE)
    print(f"  float64 block at T={t}: {time.time() - started:.1f}s; "
          f"g in [{float(ours['g'].min()):.3g}, {float(ours['g'].max()):.3g}], "
          f"chunk g_sum min {float(ours['g_sum'].min()):.3g}, "
          f"|out| max {float(ours['out'].abs().max()):.3g}")

    passed = True
    bf16_out = None
    for dtype in (dtypes or (torch.float64,)):
        started = time.time()
        theirs = _block_module_forward(x, w, dtype)
        if dtype == torch.bfloat16:
            bf16_out = theirs["out"]
        gated = dtype != torch.bfloat16
        print(f"  module {str(dtype).removeprefix('torch.')}: {time.time() - started:.1f}s"
              + (f"; gate rel-frob <= {tol:g} on o, y, out" if gated
                 else "; the model's own dtype, reported not gated"))
        print(f"    {'point':<6} {'module op':<12} {'rel frob':>10} {'max |diff|':>12}")
        for key, op, layout in BLOCK_POINTS:
            frob, max_diff = _block_compare(layout(ours, t), theirs[key])
            verdict = ""
            if gated and key in ("o", "y", "out"):
                ok = frob <= tol
                passed &= ok
                verdict = "  ok" if ok else "  FAIL"
            print(f"    {key:<6} {op:<12} {frob:>10.3e} {max_diff:>12.3e}{verdict}")
    if quant:
        _block_quant_table(t, x, w, ours, bf16_out)
    _check(passed, "the block reference disagrees with the module; see the table above")
    _report("gdn_block reference")


if __name__ == "__main__":
    import argparse
    import os

    import torch

    from golden import run

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-p", "--platform", dest="backend_type", choices=["a2a3", "a5"], default="a2a3")
    parser.add_argument("--sim", dest="execution_mode", action="store_true")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--seq-len", type=int, default=None, help="override the standalone or packed token count")
    parser.add_argument("--weights", type=str, default=None,
                        help="a real layer from weights.py; default: random weights")
    parser.add_argument("--checkpoint-weights", action="store_true", default=False,
                        help="only the case whose INT8 projections are prepared by the "
                             "checkpoint loader, which a default run also includes")
    parser.add_argument("--resume", action="store_true", default=False)
    parser.add_argument("--packed", action="store_true", default=False)
    parser.add_argument("--row-starts", type=str, default="0,256")
    parser.add_argument("--rounds", type=int, default=0,
                        help="also time the block over this many rounds (device only)")
    parser.add_argument("--save-data", action="store_true", default=False)
    parser.add_argument("--golden-data", type=str, default=None)
    parser.add_argument("--runtime-dir", type=str, default=None)
    parser.add_argument("--enable-chip-swimlane", type=int, nargs="?", const=1, default=0,
                        choices=range(5))
    parser.add_argument("--compile-only", action="store_true", default=False)
    parser.add_argument("--check-seq-len", type=int, default=BLOCK_CHECK_SEQ,
                        help="tokens the block reference check compares over")
    parser.add_argument("--module-dtype", type=str, default="float64",
                        help="comma-separated dtypes to run the module in for the reference "
                             "check; float64 and float32 are gated, bfloat16 is reported")
    parser.add_argument("--check-tol", type=float, default=BLOCK_CHECK_TOL,
                        help="the block reference check's relative Frobenius gate")
    parser.add_argument("--quant", action="store_true",
                        help="also report the W8A8 chain's variants against the truth")
    parser.add_argument("--golden-only", action="store_true",
                        help="stop after the block reference check; it needs no device")
    args = parser.parse_args()

    # The host goldens are CPU-only and gated behind `--golden-only`: the device CI
    # runner's time belongs to the device, and the cases below score their own output
    # against this operator's Torch golden anyway.
    if args.golden_only:
        run_block_goldens(
            t=args.check_seq_len, weights_path=args.weights,
            dtypes=tuple(getattr(torch, name.strip()) for name in args.module_dtype.split(",")),
            tol=args.check_tol, quant=args.quant)
        raise SystemExit(0)

    seq_tile = PACKED_SEQ_TILE if args.packed else DEFAULT_TEST_SEQ_LEN
    cases = [args.seq_len] if args.seq_len is not None else (DEFAULT_CASES if args.packed else (DEFAULT_TEST_SEQ_LEN,))
    if any(t < seq_tile or t % seq_tile for t in cases):
        parser.error(f"--seq-len must be a positive multiple of {seq_tile}")
    if args.packed and (args.golden_data or args.runtime_dir or args.save_data):
        parser.error("packed block validation does not support save or replay options")
    if len(cases) > 1 and (args.golden_data or args.runtime_dir):
        parser.error("--golden-data and --runtime-dir carry one shape; name it with --seq-len")
    if args.checkpoint_weights and (args.packed or args.weights):
        parser.error("--checkpoint-weights draws its own layer and runs the standalone block; "
                     "it takes neither --packed nor --weights")
    plan = [(t, args.packed, args.resume, args.checkpoint_weights) for t in cases]
    if args.seq_len is None and not (args.packed or args.resume or args.rounds
                                     or args.checkpoint_weights or args.save_data
                                     or args.golden_data or args.runtime_dir):
        plan.append((DEFAULT_CASES[0], True, True, False))
        if args.weights is None:
            # The same block over weights the checkpoint loader produced rather than
            # ones this entry quantized. A named real layer runs its own case instead.
            plan.append((DEFAULT_TEST_SEQ_LEN, False, False, True))

    if args.rounds:
        os.environ["PYPTO_BENCH"] = "1"
        os.environ["PYPTO_BENCH_ROUNDS"] = str(args.rounds)
        os.environ["PYPTO_BENCH_WARMUP"] = "5"

    for t, packed, resume, checkpoint in plan:
        if packed:
            starts = tuple(int(value) for value in args.row_starts.split(","))
            state_rows = tuple(2 * owner + 1 for owner in range(len(starts)))
            print(f"[case] gdn_block packed T={t} starts={starts} resume={resume}", flush=True)
            golden_fn = None if args.compile_only else partial(golden_gdn_block_packed, weights_path=args.weights)
            result = run(
                fn=build_packed_kernel(t=t, rows=len(starts)),
                specs=build_packed_tensor_specs(t=t, starts=starts, state_rows=state_rows,
                                                pool_rows=2 * len(starts) + 1,
                                                weights=args.weights, resume=resume),
                golden_fn=golden_fn,
                config=run_config(args.backend_type, args.execution_mode, args.device,
                                  args.enable_chip_swimlane, t=t),
                compare_fn={"out": compare_packed_out,
                            "conv_state": compare_packed_cache("conv_state", state_rows),
                            "final_state": compare_packed_cache("final_state", state_rows)},
                compile_only=args.compile_only,
            )
            if not result.passed:
                if result.error:
                    print(result.error)
                raise SystemExit(f"FAILED at packed GDN block T={t}")
            continue
        source = " checkpoint-weights" if checkpoint else ""
        print(f"[case] gdn_block T={t}{source} resume={resume}", flush=True)
        result = run(
            fn=build_kernel(t=t),
            specs=build_tensor_specs(t=t, weights=args.weights, resume=resume, checkpoint=checkpoint),
            golden_fn=golden_gdn_block,
            golden_data=args.golden_data,
            runtime_dir=args.runtime_dir,
            save_data=args.save_data,
            config=run_config(args.backend_type, args.execution_mode, args.device, args.enable_chip_swimlane, t=t),
            rtol=1e-2,
            atol=1e-5,
            compare_fn=block_comparators(args.weights, resume, args.golden_data),
            compile_only=args.compile_only,
        )
        if not result.passed:
            if result.error:
                print(result.error)
            # Stop at the first failure: one device failure poisons the chip run
            # lane, so every later case reports a failure it did not cause.
            raise SystemExit(f"FAILED at T={t}{source}")
