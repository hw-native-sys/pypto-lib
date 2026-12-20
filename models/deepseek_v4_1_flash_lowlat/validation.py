# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Build static operator fixtures and run their distributed A5 goldens."""

import argparse
import inspect

if not __package__:
    __package__ = "models.deepseek_v4_1_flash_lowlat"

import pypto.language as pl
import torch
import torch.nn.functional as F
from pypto.ir import DistributedConfig

from golden import TensorSpec, run

from .config import C1A_STORAGE_ROWS, C2A_STORAGE_ROWS, TP_SIZE
from .engram import KV_OUT, golden_engram_projection
from .input_pack import prepare_compressed_lens
from .quant import pack_fp4_panels, pack_fp8_nz, pack_mx_b_scale


def operator_specs(entry, initial):
    types = {pl.UINT8: torch.uint8, pl.BF16: torch.bfloat16, pl.FP32: torch.float32, pl.INT32: torch.int32, pl.INT64: torch.int64,
             pl.FP8E4M3FN: torch.float8_e4m3fn, pl.FP8E8M0: torch.float8_e8m0fnu}
    annotations = inspect.get_annotations(entry._func, eval_str=True)
    return [TensorSpec(name, list(annotations[name].shape), types[annotations[name].dtype],
                       init_value=initial.get(name)) for name in entry.param_names]


def small_fp8(shape):
    return pack_fp8_nz(torch.randint(-3, 4, shape, dtype=torch.int8).to(torch.float8_e4m3fn))


def small_fp4_indices(shape, padding):
    """Generate small signed E2M1 weights with zero-padded local channels."""
    codes = torch.randint(-5, 6, shape, dtype=torch.int8)
    indices = torch.where(codes < 0, 8 - codes, codes).to(torch.uint8)
    return F.pad(indices, padding)


def small_fp4_panels(shape, n_tile, padding=()):
    return pack_fp4_panels(small_fp4_indices(shape, padding), n_tile)


def small_scale(shape):
    return pack_mx_b_scale(torch.randint(119, 123, shape, dtype=torch.uint8)).view(torch.float8_e8m0fnu)


def exact_fp8_bytes(actual, expected, **kwargs):
    mismatches = (actual.view(torch.uint8) != expected.view(torch.uint8)).sum().item()
    return mismatches == 0, f"{mismatches} packed bytes differ"


def run_operator(entry, specs, golden, *, rtol, atol, compare_fn=None, window_sources=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("-p", "--platform", choices=("a5",), default="a5")
    parser.add_argument("--spec-tokens", type=int, choices=(5, 7), default=5)
    parser.add_argument("--routed-layout", choices=("native", "nz"), default="native")
    parser.add_argument("--tp", choices=(2, 4, 8), type=int, default=TP_SIZE)
    parser.add_argument("-d", "--device", default=",".join(map(str, range(TP_SIZE))))
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--runtime-dir", type=str, default=None)
    args = parser.parse_args()
    devices = [int(value) for value in args.device.split(",")]
    if len(devices) != TP_SIZE or len(set(devices)) != TP_SIZE or min(devices) < 0:
        parser.error(f"expected {TP_SIZE} distinct non-negative device IDs")
    config = dict(backend_type="a5", execution_mode=False, distributed_config=DistributedConfig(device_ids=devices))
    torch.manual_seed(71)
    result = run(
        fn=entry,
        specs=specs(),
        golden_fn=golden,
        rtol=rtol,
        atol=atol,
        compare_fn=compare_fn,
        window_sources=window_sources,
        config=config,
        compile_only=args.compile_only,
        runtime_dir=args.runtime_dir,
        a5_default_runtime="host_build_graph",
    )
    if not result.passed:
        raise SystemExit(result.error or 1)


def test_tp8_routed_nz():
    """Check lane and panel order independently of the inverse conversion."""
    from .quant import pack_routed_nz, unpack_routed_nz

    rng = torch.Generator().manual_seed(71)
    gate = torch.randint(256, (2, 5, 2, 2560, 64), dtype=torch.uint8, generator=rng)
    down = torch.randint(256, (2, 20, 320, 128), dtype=torch.uint8, generator=rng)
    nz_gate, nz_down = pack_routed_nz(gate, down)
    expected_gate = gate.view(2, 5, 2, 20, 128, 4, 16).transpose(-2, -3)
    expected_down = down.transpose(1, 2).reshape(2, 2, 160, 32, 5, 16).permute(0, 3, 1, 4, 2, 5)
    assert torch.equal(nz_gate.view_as(expected_gate), expected_gate)
    assert torch.equal(nz_down.view_as(expected_down), expected_down)
    restored_gate, restored_down = unpack_routed_nz(nz_gate, nz_down)
    assert torch.equal(restored_gate, gate)
    assert torch.equal(restored_down, down)


def test_engram_projection():
    """Compare both packed scale banks and every TP column boundary with dense projection."""
    generator = torch.Generator().manual_seed(41)
    k = 128
    activation = torch.randint(-4, 5, (2, 6, k), generator=generator).float()
    weight = torch.randint(-4, 5, (2, k, KV_OUT), dtype=torch.int8, generator=generator).to(torch.float8_e4m3fn)
    codes = torch.randint(124, 131, (2, k // 32, KV_OUT), dtype=torch.uint8, generator=generator)
    scales = (codes.float() - 127).exp2().repeat_interleave(32, dim=1)
    expected = (activation @ (weight.float() * scales)).bfloat16()
    for tp in (2, 4, 8):
        weights = weight.chunk(tp, dim=-1)
        packed = [pack_mx_b_scale(shard).flatten(0, 1) for shard in codes.chunk(tp, dim=-1)]
        actual = golden_engram_projection(activation, weights, packed)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_table_capacities():
    import pytest

    from .decode_fwd_lowlat import build_tensor_specs, validate_table_capacities

    for window, draft, field in ((1, 2, "target_window_table"), (2, 1, "draft_table")):
        with pytest.raises(ValueError, match=field):
            validate_table_capacities(torch.empty(1, window), torch.empty(3, 1, draft))
    validate_table_capacities(torch.empty(1, 2), torch.empty(3, 1, 2))
    validate_table_capacities(torch.empty(1, 3), torch.empty(3, 1, 4))
    specs = {spec.name: spec for spec in build_tensor_specs()}
    for name in ("target_window_table", "draft_table"):
        pages = specs[name].init_value
        torch.testing.assert_close(pages, torch.tensor([0, 1], dtype=torch.int32).expand_as(pages))


def test_long_context_specs():
    import pytest

    from . import decode_fwd_lowlat as decode
    from . import decode_metadata as state

    for start_pos in (16384, 131072):
        specs = {spec.name: spec for spec in decode.build_tensor_specs(start_pos=start_pos, decode_steps=110)}
        limit = start_pos + max(111 * decode.ROWS, decode.BLOCK_SIZE)
        prefix_pages = (limit + decode.BLOCK_SIZE - 1) // decode.BLOCK_SIZE
        window_pages = (decode.WINDOW + decode.ROWS + decode.BLOCK_SIZE - 2) // decode.BLOCK_SIZE + 1
        meta = specs["state_meta"].init_value[:, 0]
        assert (meta[:, state.STATE_ANCHOR] == start_pos).all()
        assert (meta[:, state.STATE_COMMITTED] == start_pos).all()
        assert (meta[:, state.STATE_LIMIT] == limit).all()
        for name in ("freqs_cos", "freqs_sin", "draft_cos", "draft_sin"):
            assert specs[name].shape[-2] == limit
        for name in ("target_window_table", "draft_table", "target_c2a_table", "target_c1a_table",
                     "c1a_index_block_table", "c2a_index_block_table"):
            pages = window_pages if name in ("target_window_table", "draft_table") else prefix_pages
            table = specs[name].init_value
            assert specs[name].shape[-1] == pages
            expected = torch.arange(decode.DECODE_BATCH * pages, dtype=table.dtype).reshape(decode.DECODE_BATCH, pages)
            torch.testing.assert_close(table, expected.expand_as(table))
        assert specs["window_cache_pool"].shape[1] == decode.FLASH.num_hidden_layers * decode.DECODE_BATCH * window_pages
        assert specs["draft_window_cache"].shape[2] == decode.DECODE_BATCH * window_pages
        for name in ("compressed_cache_pool", "index_cache_pool", "index_cache_scale_pool"):
            assert specs[name].shape[1] == decode.COMPRESSED_SOURCE_UNITS * decode.DECODE_BATCH * prefix_pages
    for start_pos, steps in ((0, 1), (2, 0), (decode.FLASH.max_position_embeddings, 1)):
        with pytest.raises(ValueError, match="positive|fixture position limit"):
            decode.build_tensor_specs(start_pos=start_pos, decode_steps=steps)


def test_gate_negative_tail_and_underflow():
    from .gate import gate_test_inputs
    from .moe_tp import golden_routes

    inputs = gate_test_inputs()
    for prefix, topk in (("target", 6), ("draft", 3)):
        logits, bias = inputs[f"{prefix}_logits"], inputs[f"{prefix}_bias"]
        ids, weights = golden_routes(torch.eye(logits.shape[0]), logits.T, bias, topk)
        torch.testing.assert_close(weights[0], torch.full((topk,), 1.5 / topk), rtol=0, atol=0)
        torch.testing.assert_close(weights[1], torch.zeros(topk), rtol=0, atol=0)
        assert ids[2].tolist() == list(range(topk, 0, -1))
        scores = F.softplus(logits[3].double()).sqrt()
        values, indices = scores.topk(topk)
        torch.testing.assert_close(ids[3], indices)
        torch.testing.assert_close(weights[3], (1.5 * values / values.sum()).float())


def test_gate_routing_ir():
    import pytest
    from pypto.debug import torch_codegen

    from .gate import gate_select_test, gate_test_inputs, golden_gate_select

    try:
        code = torch_codegen(gate_select_test.specialize())
    except ValueError as error:
        if "Unsupported op 'tile.mrgsort_format2'" not in str(error):
            raise
        pytest.skip("torch_codegen lacks tile.mrgsort_format2; gate.py runs the compiled A5 case")
    functions = {}
    exec(code, functions)
    tensors = {spec.name: spec.create_tensor() for spec in operator_specs(gate_select_test, gate_test_inputs())}
    expected = {name: value.clone() for name, value in tensors.items()}
    golden_gate_select(expected)
    functions["gate_select_test"](*(tensors[name] for name in gate_select_test.param_names))
    for name in ("active_experts", "count"):
        torch.testing.assert_close(tensors[name], expected[name], rtol=0, atol=0)
    torch.testing.assert_close(tensors["coefficients"], expected["coefficients"], rtol=1e-5, atol=0)
    for prefix in ("target", "draft"):
        torch.testing.assert_close(tensors[f"{prefix}_ids"], expected[f"{prefix}_ids"], rtol=0, atol=0)
        weights = tensors[f"{prefix}_weights"]
        reference = expected[f"{prefix}_weights"]
        torch.testing.assert_close(weights[:2], reference[:2], rtol=0, atol=0)
        torch.testing.assert_close(weights[2:], reference[2:], rtol=1e-5, atol=0)


@pl.jit
def _compressed_lens_case(
    positions: pl.Tensor[[16], pl.INT32],
    c1a: pl.Out[pl.Tensor[[16], pl.INT32]],
    c2a: pl.Out[pl.Tensor[[16], pl.INT32]],
):
    prepare_compressed_lens(positions, c1a, 0, C1A_STORAGE_ROWS)
    prepare_compressed_lens(positions, c2a, 1, C2A_STORAGE_ROWS)
    return c1a, c2a


def test_prepare_compressed_lens():
    """Execute the length producer's IR against one-page histories on CPU."""
    from pypto.debug import torch_codegen

    inputs = [-2, -1, 0, 1, 2, 3, 4, 126, 127, 128, 129, 130, -1, -1, -1, -1]
    positions = torch.tensor(inputs, dtype=torch.int32)
    c1a = torch.full_like(positions, -1)
    c2a = torch.full_like(positions, -1)
    functions = {}
    exec(torch_codegen(_compressed_lens_case.specialize()), functions)
    functions["_compressed_lens_case"](positions, c1a, c2a)
    assert c1a.tolist() == [0, 0, 1, 2, 3, 4, 5, 127, 128, 128, 128, 128, 0, 0, 0, 0]
    assert c2a.tolist() == [0, 0, 0, 1, 1, 2, 2, 63, 64, 64, 64, 64, 0, 0, 0, 0]


def test_engram_nonzero_update():
    from .engram import D, HC_MULT, T_PAD, golden_engram_update

    owners = torch.arange(T_PAD) % 2
    ids = owners[None, :, None].expand(2, T_PAD, 2)
    payload = torch.tensor([[1, -2], [3, -3]]).to(torch.float8_e4m3fn).view(torch.uint8).unsqueeze(-1)
    scales = torch.tensor([[127, 128], [126, 127]], dtype=torch.uint8).unsqueeze(-1)
    columns = torch.tensor([1, -1, 2, -2, 3]).repeat_interleave(D).float()
    x = torch.full((T_PAD, HC_MULT, D), 0.5)
    gain = torch.full((HC_MULT, D), D**-0.5)
    output = torch.empty(2, 2, T_PAD, HC_MULT, D)
    weight = torch.zeros(2, 64, columns.numel() // 2)
    weight[:, 0] = columns.reshape(2, -1)
    factors = torch.full((2, 2, weight.shape[-1]), 127, dtype=torch.uint8)
    tensors = dict(ids=ids, projection=weight, projection_scale=factors, gain=gain, hidden=x, output=output)
    golden_engram_update(tensors, payload.expand(-1, -1, 32), scales)
    # Dense projection of the first lookup channel, in global vocabulary and column order.
    lookup = torch.tensor([[1.0, 1.5], [-4.0, -3.0]])[:, owners]
    kv = (lookup[..., None] @ columns[None, :]).bfloat16().float()
    keys, value = kv[..., :HC_MULT * D].unflatten(-1, (HC_MULT, D)), kv[..., None, HC_MULT * D:]
    dot = (F.rms_norm(x, (D,), eps=1e-6) * gain * F.rms_norm(keys, (D,), eps=1e-6)).sum(-1) / D**0.5
    gate = torch.sigmoid(dot.sign() * dot.abs().sqrt())
    expected = (x + gate[..., None] * value).bfloat16().float()
    torch.testing.assert_close(output, expected.expand_as(output), rtol=0, atol=0)
    assert ((expected - x).abs().amax(dim=(-1, -2)) > 0).all()


def test_decode_publication():
    import pytest

    from . import decode_metadata as state
    from .decode_fwd_lowlat import DSPARK_QUERY_WIDTH, VOCAB, verify_decode_state_outputs

    width = DSPARK_QUERY_WIDTH
    meta = torch.zeros(2, 1, state.REJECTION_STATE_META_WIDTH, dtype=torch.int32)
    meta[..., state.STATE_VALID] = 1
    meta[..., state.STATE_GENERATION] = 1
    meta[..., state.STATE_LIMIT] = 64
    meta[..., state.STATE_ANCHOR] = 3
    meta[..., state.STATE_COMMITTED] = 3
    meta[..., state.STATE_DRAFT_COUNT] = width
    probs = meta[..., state.STATE_PROPOSAL_START:].view(torch.float32).unflatten(-1, (width, VOCAB))
    probs.fill_(1 / VOCAB)
    expected = [0, 106083, 113050, 56688, 92283, 90643, 12914, 39036]
    tokens = torch.tensor(expected[:width + 1]).repeat(2, 1, 1)
    committed = torch.ones(2, 1, dtype=torch.int32)
    outputs = dict(state_meta=meta, state_tokens=tokens, draft_ids=tokens[..., 1:].clone(),
                   accepted_counts=committed.clone(), confidences=torch.full((2, 1, width), 0.5),
                   last_sampled=tokens[..., 0], committed=committed, accepted_ids=tokens.int())
    verify_decode_state_outputs(outputs)
    # A wrong token can be replicated consistently across ranks and saved state.
    tokens[..., 1] = 0
    outputs["draft_ids"][..., 0] = 0
    with pytest.raises(AssertionError, match="Unexpected draft tokens"):
        verify_decode_state_outputs(outputs)
    tokens[..., 1] = 106083
    outputs["draft_ids"][..., 0] = 106083
    committed[1, 0] = 0
    with pytest.raises(ValueError, match="committed"):
        verify_decode_state_outputs(outputs)
    committed.fill_(1)
    # Each rank publishes internally consistent state for a different accepted prefix.
    outputs["accepted_counts"][1, 0] = 6
    meta[1, 0, state.STATE_ANCHOR] = 8
    meta[1, 0, state.STATE_COMMITTED] = 8
    outputs["draft_ids"][1] += 6
    tokens[1, :, 1:] += 6
    with pytest.raises(AssertionError, match="accepted_counts"):
        verify_decode_state_outputs(outputs)
    outputs["accepted_counts"][1] = 1
    meta[1] = meta[0]
    tokens[1] = tokens[0]
    outputs["draft_ids"][1] = outputs["draft_ids"][0]

    outputs["accepted_ids"][1, 0, 1:] = -1
    verify_decode_state_outputs(outputs)
    outputs["accepted_ids"][1, 0, 0] += 1
    with pytest.raises(AssertionError, match="accepted_ids"):
        verify_decode_state_outputs(outputs)
    outputs["accepted_ids"][1, 0, 0] = outputs["accepted_ids"][0, 0, 0]
    outputs["confidences"][1, 0, 0] = 0.75
    with pytest.raises(AssertionError, match="confidences"):
        verify_decode_state_outputs(outputs)
    outputs["confidences"][1, 0, 0] = 0.5
    probs[1, 0, 0] = 0
    probs[1, 0, 0, 0] = 1
    with pytest.raises(AssertionError, match="Stored proposals"):
        verify_decode_state_outputs(outputs)


def test_window_publish_bytes():
    from .config import BLOCK_SIZE, FLASH, T_PAD, WINDOW_CACHE_BYTES
    from .qkv_proj_rope import golden_window_publish

    width = FLASH.head_dim
    source = torch.ones(T_PAD, width, dtype=torch.bfloat16)
    source[:, 1::2] = -1
    slots = torch.full((T_PAD,), -1, dtype=torch.int64)
    slots[0] = BLOCK_SIZE - 1
    cache = torch.full((1, BLOCK_SIZE, 1, WINDOW_CACHE_BYTES), 165, dtype=torch.uint8)
    cos = torch.ones(T_PAD, FLASH.qk_rope_head_dim // 2)
    golden_window_publish(dict(source=source, gamma=torch.ones_like(source[0]), cos=cos, sin=cos * 0,
                               slots=slots, cache=cache))
    row = cache[0, -1, 0]
    payload = (source[0].float() * 256).to(torch.float8_e4m3fn).view(torch.uint8)
    scales = torch.full((width // 32,), 1 / 256, dtype=torch.bfloat16).view(torch.uint8)
    torch.testing.assert_close(row[:width], payload)
    torch.testing.assert_close(row[width:], scales)
    assert (cache[0, :-1] == 165).all()
