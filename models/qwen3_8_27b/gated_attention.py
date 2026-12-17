# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Qwen3.8-27B gated attention, the mixer of the 16 full-attention layers, in W8A8:

    out = o_proj( attention(rope(norm(q)), rope(norm(k)), v) * sigmoid(gate) )

Eight operators as one program: the per-token quantiser, `q_proj` (query and
gate per head), `k_proj` and `v_proj` against the same quantised activation,
the q/k norm and RoPE, the causal GQA attention core, the gate fused with the
quantiser `o_proj` wants, then `o_proj`. The projections are `a8w8_linear` at
four shapes; the other three operators are this stage's own.
"""
import pypto.language as pl

from models.qwen3_8_27b import (
    a8w8_linear, attn_core, prefill_kv_read, prefill_kv_write, utils, attn_gate_quant, qk_rmsnorm_rope,
    quant_x,
)
from models.qwen3_8_27b.config import KV_PAGE_SIZE, QWEN3_8_27B

# model config
HIDDEN = QWEN3_8_27B.hidden_size
HQ = QWEN3_8_27B.num_attention_heads
HKV = QWEN3_8_27B.num_key_value_heads
D = QWEN3_8_27B.head_dim
ROT = QWEN3_8_27B.rotary_dim
EPS = QWEN3_8_27B.rms_norm_eps
QG_WIDTH = 2 * HQ * D           # q_proj: query and gate per head
KV_WIDTH = HKV * D
O_WIDTH = HQ * D
# validation
DEFAULT_CASES = (256, 512)
# `prefill_kv_write` gives every owner two whole pages, so two row starts floor at 512.
PACKED_CASES = (768,)
BENCH_SEQ = 8192        # prefill tokens, selected explicitly with --seq-len

# Bytes per ring, one entry per scope depth, 0 leaving a ring at its default. The stage
# scopes allocate on ring 1; a scalar here would reserve the same bytes on all four. The
# heap holds what is in flight rather than the whole intermediate set, so it is sized
# from what the program runs on rather than from the 0.54 GiB those intermediates total
# at T = 8192.
ATTN_RING_HEAP = [0, 2 * 1024 * 1024 * 1024, 0, 0]

# tiling; each projection shape gets its own patch
M_TILE, N_TILE, K_TILE = 128, 128, 512
MAX_GROUP = 8           # largest output-tile patch a block walks, per axis
RING_SLOTS = 2          # GM transport depth; the on-chip reserve stays at 1


def _patch(blocks: int, cap: int = MAX_GROUP) -> int:
    """The largest even patch side dividing `blocks`, capped at `cap`."""
    for side in (8, 4, 2):
        if side <= cap and blocks % side == 0:
            return side
    return 1


def build_kernel(t: int, max_pages: int, rows: int = 1, inline: bool = False, *, config=QWEN3_8_27B):
    """The mixer at one shape, over `rows` requests packed into one token extent.

    Eight operators as inlined callees. Each request owns its own paged cache; one
    request is the same program with a one-entry descriptor set, so there is no separate
    single-owner builder and standalone validation runs the composed implementation.
    """
    HIDDEN = config.hidden_size
    HQ, HKV = config.num_attention_heads, config.num_key_value_heads
    O_WIDTH, KV_WIDTH = config.attention_q_width, config.attention_kv_width
    QG_WIDTH = 2 * O_WIDTH
    op_quant = quant_x.build_kernel(hidden=HIDDEN, inline=True)
    op_rope = qk_rmsnorm_rope.build_kernel(heads=HQ, kv_heads=HKV, inline=True)
    op_attn = attn_core.build_kernel(HQ, HKV, inline=True)
    op_gate = attn_gate_quant.build_kernel(HQ, inline=True)
    if t % attn_core.KV_TILE or rows < 1 or rows * max_pages < t // KV_PAGE_SIZE:
        raise ValueError("packed attention needs whole KV tiles and sufficient cache pages")
    if attn_core.KV_TILE % KV_PAGE_SIZE:
        raise ValueError("the attention tile must contain whole cache pages")
    m_group = _patch(t // M_TILE)
    # k_proj and v_proj are 8 output tiles wide: an 8 x 8 patch would leave T / 1024
    # blocks and most of the cube cores idle
    kv_m_group = _patch(t // M_TILE, cap=4)
    op_q = a8w8_linear.build_kernel(m=t, k=HIDDEN, n=QG_WIDTH, name="q_proj", inline=True,
                                    m_tile=M_TILE, n_tile=N_TILE, k_tile=K_TILE,
                                    m_group=m_group, n_group=_patch(QG_WIDTH // N_TILE),
                                    ring_slots=RING_SLOTS)
    op_k = a8w8_linear.build_kernel(m=t, k=HIDDEN, n=KV_WIDTH, name="k_proj", inline=True,
                                    m_tile=M_TILE, n_tile=N_TILE, k_tile=K_TILE,
                                    m_group=kv_m_group, n_group=2, ring_slots=RING_SLOTS)
    op_v = a8w8_linear.build_kernel(m=t, k=HIDDEN, n=KV_WIDTH, name="v_proj", inline=True,
                                    m_tile=M_TILE, n_tile=N_TILE, k_tile=K_TILE,
                                    m_group=kv_m_group, n_group=2, ring_slots=RING_SLOTS)
    # o_proj takes an 8 x 2 patch of output tiles rather than the 8 x 8 `_patch` gives,
    # which leaves 40 blocks for 24 cores
    op_o = a8w8_linear.build_kernel(m=t, k=O_WIDTH, n=HIDDEN, name="o_proj", inline=True,
                                    m_tile=M_TILE, n_tile=N_TILE, k_tile=K_TILE,
                                    m_group=m_group, n_group=2, ring_slots=RING_SLOTS)
    kv_write = prefill_kv_write.build_kernel(t=t, rows=rows, max_pages=max_pages, kv_width=KV_WIDTH, inline=True)
    kv_read = prefill_kv_read.build_kernel(rows=rows, max_pages=max_pages, kv_width=KV_WIDTH, inline=True)
    bias_width = 2 * attn_core.KV_TILE - attn_core.ROW_TILE

    @(pl.jit.inline if inline else pl.jit)
    def qwen3_gated_attention(
        x: pl.Tensor[[t, HIDDEN], pl.BF16],
        w_q: pl.Tensor[[QG_WIDTH, HIDDEN], pl.INT8],
        w_q_scale: pl.Tensor[[QG_WIDTH], pl.FP32],
        w_k: pl.Tensor[[KV_WIDTH, HIDDEN], pl.INT8],
        w_k_scale: pl.Tensor[[KV_WIDTH], pl.FP32],
        w_v: pl.Tensor[[KV_WIDTH, HIDDEN], pl.INT8],
        w_v_scale: pl.Tensor[[KV_WIDTH], pl.FP32],
        w_o: pl.Tensor[[HIDDEN, O_WIDTH], pl.INT8],
        w_o_scale: pl.Tensor[[HIDDEN], pl.FP32],
        q_norm_w: pl.Tensor[[D], pl.BF16],
        k_norm_w: pl.Tensor[[D], pl.BF16],
        rope_cos: pl.Tensor[[t, ROT], pl.FP32],
        rope_sin: pl.Tensor[[t, ROT], pl.FP32],
        mask_bias: pl.Tensor[[attn_core.ROW_TILE, bias_width], pl.FP32],
        row_base: pl.Tensor[[t], pl.INT32],
        row_owner: pl.Tensor[[t], pl.INT32],
        page_bases: pl.Tensor[[rows], pl.INT32],
        visible_pages: pl.Tensor[[rows], pl.INT32],
        block_table: pl.Tensor[[rows, max_pages], pl.INT32],
        layer_base: pl.Scalar[pl.INDEX],
        k_pages: pl.InOut[pl.Tensor[[prefill_kv_write.KVROWS_DYN, KV_WIDTH], pl.BF16]],
        v_pages: pl.InOut[pl.Tensor[[prefill_kv_write.KVROWS_DYN, KV_WIDTH], pl.BF16]],
        out: pl.Out[pl.Tensor[[t, HIDDEN], pl.BF16]],
    ):
        k_pages.bind_dynamic(0, prefill_kv_write.KVROWS_DYN)
        v_pages.bind_dynamic(0, prefill_kv_write.KVROWS_DYN)
        x_q = pl.create_tensor([t, HIDDEN], dtype=pl.INT8)
        x_scale = pl.create_tensor([1, t], dtype=pl.FP32)
        op_quant(x, x_q, x_scale)
        qg = pl.create_tensor([t, QG_WIDTH], dtype=pl.BF16)
        k = pl.create_tensor([t, KV_WIDTH], dtype=pl.BF16)
        v = pl.create_tensor([t, KV_WIDTH], dtype=pl.BF16)
        op_q(x_q, x_scale, w_q, w_q_scale, qg)
        op_k(x_q, x_scale, w_k, w_k_scale, k)
        op_v(x_q, x_scale, w_v, w_v_scale, v)
        q_rot = pl.create_tensor([t, O_WIDTH], dtype=pl.BF16)
        k_rot = pl.create_tensor([t, KV_WIDTH], dtype=pl.BF16)
        op_rope(qg, k, q_norm_w, k_norm_w, rope_cos, rope_sin, q_rot, k_rot)
        kv_write(k_rot, v, row_base, row_owner, page_bases,
                 block_table, layer_base, k_pages, v_pages)
        scratch_rows = rows * max_pages * KV_PAGE_SIZE
        k_all = pl.create_tensor([scratch_rows, KV_WIDTH], dtype=pl.BF16)
        v_all = pl.create_tensor([scratch_rows, KV_WIDTH], dtype=pl.BF16)
        kv_read(k_pages, v_pages, block_table, visible_pages, layer_base, k_all, v_all)
        attended = pl.create_tensor([t, O_WIDTH], dtype=pl.BF16)
        op_attn(q_rot, k_all, v_all, mask_bias, row_base, row_owner,
                        page_bases, attended)
        act_q = pl.create_tensor([t, O_WIDTH], dtype=pl.INT8)
        act_scale = pl.create_tensor([1, t], dtype=pl.FP32)
        op_gate(attended, qg, act_q, act_scale)
        op_o(act_q, act_scale, w_o, w_o_scale, out)
        return k_pages, v_pages, out

    return qwen3_gated_attention


# acceptance: the gate is the distance to the W8A8 golden, as a fraction of
# what quantization itself costs, whole-tensor and on the worst token row.
# An output mirrored across the reference would sit at 2.0.
MAX_VS_GOLDEN = 0.50            # whole tensor
MAX_ROW_VS_GOLDEN = 0.75        # worst token row
# The cache is a copy of what the chain already computed, so its distance to the float64
# truth is the floor itself; these bound the diagnostic side of the same comparison.
MAX_CACHE_OVER_FLOOR = 1.15
MAX_CACHE_ROW_OVER_FLOOR = 1.25

INPUT_NAMES = ("x", "w_q", "w_q_scale", "w_k", "w_k_scale", "w_v", "w_v_scale",
               "w_o", "w_o_scale", "q_norm_w", "k_norm_w")


def build_tensor_specs(t: int = BENCH_SEQ, starts: tuple[int, ...] = (0,),
                       bases: tuple[int, ...] = (0,), max_pages: int | None = None,
                       weights: str | None = None):
    """One descriptor set per packed request; a single request is the one-entry case."""
    import torch
    from golden import ScalarSpec, TensorSpec

    from models.qwen3_8_27b import reference

    if not starts or len(starts) != len(bases):
        raise ValueError("packed attention needs one page base per row start")
    if any(base % (attn_core.KV_TILE // KV_PAGE_SIZE) for base in bases):
        raise ValueError("packed attention prefixes must align to the attention KV tile")
    rows = len(starts)
    ends = starts[1:] + (t,)
    visible = [base + (end - start) // KV_PAGE_SIZE
               for base, start, end in zip(bases, starts, ends)]
    max_pages = max_pages if max_pages is not None else max(visible)
    cache = prefill_kv_write._inputs(t, starts, bases, max_pages, KV_PAGE_SIZE)
    pool_rows = cache["k_pages"].shape[0]
    # Each request resumes at its own cached prefix, so RoPE runs on absolute positions
    # per request rather than on the packed offset.
    positions = torch.cat([
        torch.arange(base * KV_PAGE_SIZE, base * KV_PAGE_SIZE + end - start)
        for base, start, end in zip(bases, starts, ends)
    ])
    cos, sin = reference.rotary_cos_sin(positions, QWEN3_8_27B)
    row_tile, kv_tile = attn_core.ROW_TILE, attn_core.KV_TILE
    bias_width = 2 * kv_tile - row_tile

    def draw(name):
        def make():
            return reference.attn_inputs(name, t, QWEN3_8_27B, weights)
        return make

    def fixed(name):
        return lambda: cache[name]

    return [
        TensorSpec("x", [t, HIDDEN], torch.bfloat16, init_value=draw("x")),
        TensorSpec("w_q", [QG_WIDTH, HIDDEN], torch.int8, init_value=draw("w_q")),
        TensorSpec("w_q_scale", [QG_WIDTH], torch.float32, init_value=draw("w_q_scale")),
        TensorSpec("w_k", [KV_WIDTH, HIDDEN], torch.int8, init_value=draw("w_k")),
        TensorSpec("w_k_scale", [KV_WIDTH], torch.float32, init_value=draw("w_k_scale")),
        TensorSpec("w_v", [KV_WIDTH, HIDDEN], torch.int8, init_value=draw("w_v")),
        TensorSpec("w_v_scale", [KV_WIDTH], torch.float32, init_value=draw("w_v_scale")),
        TensorSpec("w_o", [HIDDEN, O_WIDTH], torch.int8, init_value=draw("w_o")),
        TensorSpec("w_o_scale", [HIDDEN], torch.float32, init_value=draw("w_o_scale")),
        TensorSpec("q_norm_w", [D], torch.bfloat16, init_value=draw("q_norm_w")),
        TensorSpec("k_norm_w", [D], torch.bfloat16, init_value=draw("k_norm_w")),
        TensorSpec("rope_cos", [t, ROT], torch.float32, init_value=lambda: cos.float()),
        TensorSpec("rope_sin", [t, ROT], torch.float32, init_value=lambda: sin.float()),
        TensorSpec("mask_bias", [row_tile, bias_width], torch.float32,
                   init_value=lambda: attn_core.causal_bias(row_tile, kv_tile)),
        TensorSpec("row_base", [t], torch.int32, init_value=fixed("row_base")),
        TensorSpec("row_owner", [t], torch.int32, init_value=fixed("row_owner")),
        TensorSpec("page_bases", [rows], torch.int32, init_value=fixed("page_bases")),
        TensorSpec("visible_pages", [rows], torch.int32,
                   init_value=lambda: torch.tensor(visible, dtype=torch.int32)),
        TensorSpec("block_table", [rows, max_pages], torch.int32,
                   init_value=fixed("block_table")),
        ScalarSpec("layer_base", torch.int64, 0, compile_runtime=True),
        TensorSpec("k_pages", [pool_rows, KV_WIDTH], torch.bfloat16, init_value=fixed("k_pages")),
        TensorSpec("v_pages", [pool_rows, KV_WIDTH], torch.bfloat16, init_value=fixed("v_pages")),
        TensorSpec("out", [t, HIDDEN], torch.bfloat16),
    ]


def row_spans(tensors, t: int | None = None):
    """Each request's `[start, end)` in the packed extent, in packed order."""
    starts = sorted(set(tensors["row_base"].tolist()))
    ends = starts[1:] + [tensors["x"].shape[0] if t is None else t]
    return list(zip(starts, ends))


def owner_prefix(tensors, pool, owner: int, first: int):
    """The cache rows an owner held before this chunk, read from the pool the gate holds."""
    from models.qwen3_8_27b import reference

    if not first:
        return None, None
    rows = reference.kv_page_rows(tensors["block_table"], owner, first, KV_PAGE_SIZE)
    base = int(tensors["layer_base"])
    return pool["k_pages"][base + rows], pool["v_pages"][base + rows]


def golden_qwen3_gated_attention(tensors):
    """Each packed request as an independent sequence over its own paged cache."""
    import torch

    from models.qwen3_8_27b import reference

    weights = {name: tensors[name] for name in INPUT_NAMES}
    base = int(tensors["layer_base"])
    for owner, (start, end) in enumerate(row_spans(tensors)):
        first = int(tensors["page_bases"][owner]) * KV_PAGE_SIZE
        if int(tensors["visible_pages"][owner]) != first // KV_PAGE_SIZE + (end - start) // KV_PAGE_SIZE:
            raise ValueError("packed attention visible pages do not cover this row")
        prefix_k, prefix_v = owner_prefix(tensors, tensors, owner, first)
        out, k_rot, v = reference.attn_w8a8(
            tensors["x"][start:end], weights, tensors["rope_cos"][start:end],
            tensors["rope_sin"][start:end], QWEN3_8_27B,
            prefix_k, prefix_v, return_cache=True)
        tensors["out"][start:end].copy_(out.to(torch.bfloat16))
        reference.write_kv_pages(tensors["k_pages"][base:], tensors["v_pages"][base:],
                                 tensors["block_table"], k_rot, v, first, KV_PAGE_SIZE,
                                 seq=owner)


def compare_out(actual, expected, inputs=None, expected_outputs=None, **_kwargs):
    """Gate each request against its own W8A8 golden, in units of the quantisation floor.

    The **gate is the distance to `expected`**, the fake-quant chain the kernels
    implement, whole-request and on the worst token row: `o_proj` sums 6144 terms that
    cancel, so an element-wise bound calls a correct kernel wrong. The truth ratio is a
    diagnostic -- gating on it alone accepts an output mirrored across the truth.
    """
    from models.qwen3_8_27b import reference

    if inputs is None or expected_outputs is None:
        return False, "packed attention needs its input cache to score every owner"
    weights = {name: inputs[name] for name in INPUT_NAMES}
    for owner, (start, end) in enumerate(row_spans(inputs)):
        first = int(inputs["page_bases"][owner]) * KV_PAGE_SIZE
        prefix_k, prefix_v = owner_prefix(inputs, expected_outputs, owner, first)
        truth = reference.attn_truth(
            inputs["x"][start:end], weights, inputs["rope_cos"][start:end],
            inputs["rope_sin"][start:end], QWEN3_8_27B, prefix_k, prefix_v)
        dev, fq = actual[start:end].double(), expected[start:end].double()

        def rel(a, b):
            return float((a - b).norm() / truth.norm())

        def worst_row(a, b):
            return float(((a - b).norm(dim=-1) / truth.norm(dim=-1)).max())

        # Each row carries its own norm here rather than the region's peak: a quiet token
        # row is where a wrong owner's output hides, and dividing by the peak would average
        # it away.
        floor, row_floor = rel(fq, truth), worst_row(fq, truth)
        near, row_near = rel(dev, fq) / floor, worst_row(dev, fq) / row_floor
        line = (f"[stats] out owner {owner}: vs W8A8 golden {near:.3f}x floor {floor:.3e}, "
                f"worst row {row_near:.3f}x its floor {row_floor:.3e}; diagnostic, "
                f"vs truth {rel(dev, truth) / floor:.3f}x")
        print(line, flush=True)
        if not (near <= MAX_VS_GOLDEN and row_near <= MAX_ROW_VS_GOLDEN):
            return False, line
    return True, "every packed attention owner passes the W8A8 floor gate"


def compare_cache(name: str):
    """Each owner's written pages against the quantisation floor; every other row exactly."""
    def compare(actual, expected, inputs=None, expected_outputs=None, **_kwargs):
        import torch

        from models.qwen3_8_27b import reference

        if inputs is None or expected_outputs is None:
            return False, f"{name}: packed cache ownership descriptors are missing"
        table = inputs["block_table"]
        base = int(inputs["layer_base"])
        weights = {key: inputs[key] for key in INPUT_NAMES}
        touched = torch.zeros(actual.shape[0], dtype=torch.bool)
        for owner, (start, end) in enumerate(row_spans(inputs)):
            first = int(inputs["page_bases"][owner]) * KV_PAGE_SIZE
            rows = base + reference.kv_page_rows(table, owner, first + end - start,
                                                 KV_PAGE_SIZE)[first:]
            touched[rows] = True
            prefix_k, prefix_v = owner_prefix(inputs, expected_outputs, owner, first)
            _, k_truth, v_truth = reference.attn_truth(
                inputs["x"][start:end], weights, inputs["rope_cos"][start:end],
                inputs["rope_sin"][start:end], QWEN3_8_27B, prefix_k, prefix_v,
                return_cache=True)
            truth = (k_truth if name == "k_pages" else v_truth).double()
            dev, fq = actual[rows].double(), expected[rows].double()
            _, over, near, _, row_over, row_near = utils.floor_ratios(dev, fq, truth)
            line = (f"[stats] {name} owner {owner}: vs truth {over:.3f}x floor, "
                    f"worst token {row_over:.3f}x; vs fake quant {near:.3f}x, "
                    f"worst token {row_near:.3f}x")
            print(line, flush=True)
            if not (over <= MAX_CACHE_OVER_FLOOR and row_over <= MAX_CACHE_ROW_OVER_FLOOR
                    and near <= MAX_VS_GOLDEN and row_near <= MAX_ROW_VS_GOLDEN):
                return False, line
        if not bool((actual[~touched] == expected[~touched]).all()):
            return False, f"{name}: rows outside this chunk changed"
        return True, f"{name}: every owner passes; unowned rows untouched"

    return compare


if __name__ == "__main__":
    import argparse

    from golden import run

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-p", "--platform", dest="backend_type", choices=["a2a3", "a5"], default="a2a3")
    parser.add_argument("--sim", dest="execution_mode", action="store_true")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--seq-len", type=int, default=None,
                        help="one shape instead of DEFAULT_CASES")
    parser.add_argument("--page-base", type=int, default=0,
                        help="cached 128-token pages before this chunk, with --seq-len")
    parser.add_argument("--weights", type=str, default=None,
                        help="one layer's BF16 self_attn tensors from weights.py; default: random weights")
    parser.add_argument("--save-data", action="store_true", default=False)
    parser.add_argument("--golden-data", type=str, default=None)
    parser.add_argument("--runtime-dir", type=str, default=None)
    parser.add_argument("--compile-only", action="store_true", default=False)
    parser.add_argument("--packed", action="store_true", default=False,
                        help="only the multi-request cases")
    parser.add_argument("--row-starts", type=str, default="0,256")
    parser.add_argument("--row-page-bases", type=str, default="0,4")
    args = parser.parse_args()
    if args.seq_len and args.seq_len % attn_core.KV_TILE:
        parser.error(f"--seq-len must be a multiple of {attn_core.KV_TILE}")
    if args.page_base % (attn_core.KV_TILE // KV_PAGE_SIZE):
        parser.error("--page-base must align to the attention core's KV tile")
    starts = tuple(int(value) for value in args.row_starts.split(","))
    bases = tuple(int(value) for value in args.row_page_bases.split(","))
    if len(starts) != len(bases) or not starts:
        parser.error("packed attention needs one page base per row start")
    # One owner is the same program with a one-entry descriptor set, so both run through
    # the packed path. A bare run takes the single-request shapes and then the packed
    # ones: with one request, a kernel that served every owner from owner 0's cache or
    # page base would pass.
    if args.seq_len:
        plan = [(args.seq_len, starts, bases) if args.packed
                else (args.seq_len, (0,), (args.page_base,))]
    else:
        plan = [] if args.packed else [(t, (0,), (0,)) for t in DEFAULT_CASES]
        plan += [(t, starts, bases) for t in PACKED_CASES]
    if len(plan) > 1 and (args.golden_data or args.runtime_dir):
        parser.error("--golden-data and --runtime-dir carry one shape; name it with --seq-len")

    for t, row_starts, page_bases in plan:
        ends = row_starts[1:] + (t,)
        max_pages = max(base + (end - start) // KV_PAGE_SIZE
                        for base, start, end in zip(page_bases, row_starts, ends)) + 2
        print(f"[case] gated_attention T={t} starts={row_starts} bases={page_bases}",
              flush=True)
        result = run(
            fn=build_kernel(t=t, rows=len(row_starts), max_pages=max_pages),
            specs=build_tensor_specs(t=t, starts=row_starts, bases=page_bases,
                                     max_pages=max_pages, weights=args.weights),
            golden_fn=None if args.compile_only else golden_qwen3_gated_attention,
            compare_fn={"out": compare_out, "k_pages": compare_cache("k_pages"),
                        "v_pages": compare_cache("v_pages")},
            config=dict(backend_type=args.backend_type,
                        execution_mode=args.execution_mode, device_id=args.device,
                        ring_heap=ATTN_RING_HEAP),
            golden_data=args.golden_data,
            runtime_dir=args.runtime_dir,
            save_data=args.save_data,
            compile_only=args.compile_only,
        )
        if not result.passed:
            if result.error:
                print(result.error)
            raise SystemExit(f"FAILED at gated_attention T={t} starts={row_starts}")
