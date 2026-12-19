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


def run_operator(
    entry, specs, golden, *, rtol, atol, compare_fn=None, window_sources=None, parser=None, prefetch=None,
):
    if parser is None:
        parser = argparse.ArgumentParser()
    parser.add_argument("-p", "--platform", choices=("a5",), default="a5")
    parser.add_argument("--tp", choices=(2, 4, 8), type=int, default=TP_SIZE)
    parser.add_argument("-d", "--device", default=",".join(map(str, range(TP_SIZE))))
    if prefetch is not None:
        parser.add_argument("--engram-prefetch", action="store_true")
        parser.add_argument("--enable-chip-swimlane", type=int, default=0, choices=range(5))
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--runtime-dir", type=str, default=None)
    parser.add_argument("--golden-data")
    args = parser.parse_args()
    devices = [int(value) for value in args.device.split(",")]
    if len(devices) != TP_SIZE or len(set(devices)) != TP_SIZE or min(devices) < 0:
        parser.error(f"expected {TP_SIZE} distinct non-negative device IDs")
    config = dict(backend_type="a5", execution_mode=False, distributed_config=DistributedConfig(device_ids=devices))
    torch.manual_seed(71)
    if prefetch is not None and args.engram_prefetch:
        if args.golden_data is not None:
            parser.error("--golden-data is not supported with --engram-prefetch")
        config["enable_chip_swimlane"] = args.enable_chip_swimlane
        result = run_prefetched_fixture(
            entry, specs(), golden, config=config, compile_only=args.compile_only, runtime_dir=args.runtime_dir,
            engram_tables=prefetch, shard_rows=1, ids_name="ids", window_name="table_buf",
            rtol=rtol, atol=atol, compare_fn=compare_fn,
        )
    else:
        if hasattr(args, "enable_chip_swimlane"):
            config["enable_chip_swimlane"] = args.enable_chip_swimlane
        result = run(
            fn=entry,
            specs=specs(),
            golden_fn=golden,
            golden_data=args.golden_data,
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
    from pypto import backend
    from pypto.debug import torch_codegen

    from .gate import gate_select_test, gate_test_inputs, golden_gate_select

    previous_backend = backend.get_backend_type() if backend.is_backend_configured() else None
    backend.reset_for_testing()
    backend.set_backend_type(backend.BackendType.Ascend950)
    try:
        code = torch_codegen(gate_select_test.specialize())
    except ValueError as error:
        if "Unsupported op 'tile.mrgsort_format2'" not in str(error):
            raise
        pytest.skip("torch_codegen lacks tile.mrgsort_format2; gate.py runs the compiled A5 case")
    finally:
        backend.reset_for_testing()
        if previous_backend is not None:
            backend.set_backend_type(previous_backend)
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
    tokens = torch.tensor([0, 106083, 113050, 56688, 92283, 90643]).repeat(2, 1, 1)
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


def run_prefetched_fixture(
    entry,
    specs,
    golden,
    *,
    config,
    compile_only,
    runtime_dir,
    engram_tables,
    shard_rows,
    ids_name,
    window_name,
    rtol=0,
    atol=0,
    compare_fn=None,
    return_tensors=False,
):
    """Run the same resident fixture with the model's mapped Host service."""
    from contextlib import contextmanager
    from pathlib import Path

    from pypto.ir import DistributedCompiledProgram
    from pypto.runtime._prebuilt import BINARY_MANIFEST, BuildKind, load_prebuilt

    from golden.runner import (
        RunResult,
        _compute_golden,
        _prepare_inputs,
        _run_l3_resident,
        _validate_compiled_spec_abi,
        normalize_config,
    )

    from .engram_sidecar import EngramSidecar, open_engram_tables

    if compile_only and runtime_dir is not None:
        return RunResult(passed=False, error="runtime_dir is incompatible with compile_only")

    if runtime_dir is None or compile_only:
        build = run(
            fn=entry,
            specs=specs,
            golden_fn=None,
            config=config,
            compile_only=True,
            a5_default_runtime="host_build_graph",
        )
        if compile_only or not build.passed:
            return build
        runtime_dir = build.work_dir

    cfg = normalize_config(config)
    ids_index = entry.param_names.index(ids_name)

    class PrefetchWorker:
        def __init__(self, worker, service):
            self.worker = worker
            self.service = service

        def __getattr__(self, name):
            return getattr(self.worker, name)

        def __call__(self, *args, config=None):
            ids = args[ids_index]
            if ids.ndim == 2:
                ids = ids.unsqueeze(0).expand(len(engram_tables[0]), -1, -1)
            self.service.run(self.worker, compiled, *args, ids=ids, config=config)

    class PrefetchProgram(DistributedCompiledProgram):
        @contextmanager
        def prepare(self, *args, **kwargs):
            with (
                open_engram_tables(*engram_tables, shard_rows) as tables,
                super().prepare(*args, **kwargs) as worker,
                EngramSidecar(tables).bind(worker, self, window_name) as service,
            ):
                yield PrefetchWorker(worker, service)

    artifact = Path(runtime_dir)
    compiled = PrefetchProgram.from_dir(artifact, distributed_config=cfg.distributed_config)
    if (artifact / BINARY_MANIFEST).is_file():

        class PrebuiltFixture:
            directory = run_directory = artifact.resolve()

            @staticmethod
            def load():
                return load_prebuilt(artifact, cfg.platform, BuildKind.DISTRIBUTED)

        compiled._artifact_runtime = PrebuiltFixture()
    _validate_compiled_spec_abi(compiled, specs)
    tensors, scalars = _prepare_inputs(specs, specs, [], None, artifact, save_data=False)
    expected = None
    if golden is not None:
        expected = _compute_golden(specs, specs, scalars, tensors, artifact, None, golden, save_data=False)
    bench = _run_l3_resident(
        compiled,
        specs,
        tensors,
        scalars,
        cfg,
        expected,
        rtol,
        atol,
        compare_fn or {},
        persistent=True,
        reset_persistent_windows=False,
        readback_outputs=return_tensors,
    )
    print("[RUN] PASS", flush=True)
    return RunResult(passed=True, work_dir=artifact, bench=bench, tensors=tensors if return_tensors else None)


def test_sidecar_gather_matches_torch():
    import numpy as np

    from .engram_sidecar import HEAD_DIM, gather_engram_rows, open_engram_tables

    generator = torch.Generator().manual_seed(46)
    payload = torch.randint(0, 255, (3, 10, HEAD_DIM), generator=generator, dtype=torch.uint8)
    payload[payload == 127] = 1
    scales = torch.randint(0, 255, (3, 10, HEAD_DIM // 32), generator=generator, dtype=torch.uint8)
    codes = torch.arange(0, 255, dtype=torch.int32)
    factors = torch.ldexp(torch.ones(255), codes - 127)
    factors[0] = 2.0**-127
    ids = torch.tensor([12, -1, 4, 10, 0, 5, 12, 9, -3, 1])
    output = np.empty((ids.numel(), HEAD_DIM), dtype=np.uint16)
    with open_engram_tables(payload, scales, 5) as tables:
        for bank in range(2):
            gather_engram_rows(ids.numpy(), bank, tables, output)
            index = ids.clamp(min=0)
            owner, row = index // 5, index % 5 + bank * 5
            fp8 = payload[owner, row].view(torch.float8_e4m3fn).float()
            scale = factors[scales[owner, row].long()].repeat_interleave(32, dim=-1)
            expected = (fp8 * scale).bfloat16()
            expected[ids < 0] = 0
            assert torch.equal(torch.from_numpy(output), expected.view(torch.uint16))


def test_sidecar_consecutive_epochs_and_failures():
    from ctypes import addressof, c_char
    from mmap import mmap
    from types import SimpleNamespace

    import numpy as np
    import pytest

    from .engram_sidecar import (
        CONTROL_ROWS,
        HEAD_DIM,
        LOOKUP_ROWS,
        WINDOW_ROWS,
        EngramSidecar,
        open_engram_tables,
    )

    native = pytest.importorskip("simpler.sidecar")
    from _task_interface import _SidecarCpuDevice

    payload = (
        torch.tensor([1, 2, 4, 8], dtype=torch.float8_e4m3fn)
        .view(torch.uint8)
        .reshape(1, 4, 1)
        .expand(1, 4, HEAD_DIM)
        .contiguous()
    )
    scales = torch.full((1, 4, HEAD_DIM // 32), 127, dtype=torch.uint8)
    with open_engram_tables(payload, scales, 2) as tables, mmap(-1, WINDOW_ROWS * HEAD_DIM * 2) as region:
        service = EngramSidecar(tables)
        state = {"entry_fn": None}
        key = object()
        worker = SimpleNamespace(_states={key: state})
        with service.bind(worker, key, "test"):
            service.mappings = [(SimpleNamespace(buf=region), 0)]
            rows = np.ndarray(
                (2, LOOKUP_ROWS, HEAD_DIM), dtype=np.uint16, buffer=region, offset=CONTROL_ROWS * HEAD_DIM * 2
            )
            old_epoch = None
            for step in range(4):
                service.ids = np.full((1, 2, LOOKUP_ROWS), step % 2, dtype=np.int32)
                service._arm()
                ring, _ = service.pending[0]
                assert ring.epoch != old_epoch
                old_epoch = ring.epoch
                device = _SidecarCpuDevice(addressof(c_char.from_buffer(region)))
                assert device.sidecar_open() == native.SidecarResult.READY
                tickets = []
                for bank in range(2):
                    result, ticket = device.sidecar_submit(bank, b"")
                    assert result == native.SidecarResult.READY
                    tickets.append(ticket)
                assert device.sidecar_submit(0, b"")[0] == native.SidecarResult.BUSY
                for bank, ticket in enumerate(tickets):
                    assert device.sidecar_wait(ticket, 0, 100_000_000)[0] == native.SidecarResult.READY
                    want = (
                        torch.tensor(float(2 ** (2 * bank + step % 2))).bfloat16().view(torch.uint16).item()
                    )
                    assert (rows[bank] == want).all()
                    assert device.sidecar_consume(ticket) == native.SidecarResult.READY
                service._retire(check=True)

            service._arm()
            with pytest.raises(TimeoutError, match="both Engram sidecar replies"):
                service._retire(check=True)
            service.ids.fill(2)
            service._arm()
            ring, future = service.pending[0]
            with pytest.raises(ValueError, match="exceeds the table size"):
                future.result()
            device = _SidecarCpuDevice(addressof(c_char.from_buffer(region)))
            assert device.sidecar_open() == native.SidecarResult.CANCELLED
            with pytest.raises(ValueError, match="exceeds the table size"):
                service._retire(check=True)


def test_engram_prefetch_gates_recurrent_writes():
    """Verify failed Engram sidecar status skips recurrent state commits while preserving guards."""
    from pypto.debug import torch_codegen

    from . import decode_metadata as state
    from .decode_metadata import (
        commit_drafts,
        decode_accept,
        store_greedy_proposal_probs,
        store_proposal_probs,
    )
    from .engram_sidecar import STATUS_OFFSET

    @pl.jit
    def _engram_accept_ir_case(
        slot_ids: pl.Tensor[[1], pl.INT32],
        generations: pl.Tensor[[1], pl.INT32],
        active_widths: pl.Tensor[[1], pl.INT32],
        sampled_ids: pl.Tensor[[6, 8], pl.INT32],
        state_tokens: pl.InOut[pl.Tensor[[1, 6], pl.INT64]],
        state_meta: pl.InOut[pl.Tensor[[1, 16 + 5 * 129280], pl.INT32]],
        accepted_ids: pl.Out[pl.Tensor[[1, 6], pl.INT32]],
        accepted_counts: pl.Out[pl.Tensor[[1], pl.INT32]],
        num_sampled: pl.Out[pl.Tensor[[1], pl.INT32]],
        last_sampled: pl.Out[pl.Tensor[[1], pl.INT64]],
        anchor_ids: pl.Out[pl.Tensor[[1], pl.INT64]],
        first_query_positions: pl.Out[pl.Tensor[[1], pl.INT32]],
        target_hidden_padded: pl.Tensor[[16, 3 * 5120], pl.BF16],
        block_tables: pl.Tensor[[3, 1, 2], pl.INT32],
        rope_cos_table: pl.Tensor[[64, 32], pl.FP32],
        rope_sin_table: pl.Tensor[[64, 32], pl.FP32],
        context_slots: pl.Out[pl.Tensor[[3, 6], pl.INT64]],
        context_rope_cos: pl.Out[pl.Tensor[[6, 32], pl.FP32]],
        context_rope_sin: pl.Out[pl.Tensor[[6, 32], pl.FP32]],
        query_rope_cos: pl.Out[pl.Tensor[[5, 32], pl.FP32]],
        query_rope_sin: pl.Out[pl.Tensor[[5, 32], pl.FP32]],
        markov_row_indices: pl.Out[pl.Tensor[[16], pl.INT32]],
        sidecar_state: pl.Tensor[[32], pl.UINT64],
    ):
        decode_accept(
            slot_ids, generations, active_widths, sampled_ids, state_tokens, state_meta,
            accepted_ids, accepted_counts, num_sampled, last_sampled, anchor_ids, first_query_positions,
            target_hidden_padded, block_tables, rope_cos_table, rope_sin_table,
            context_slots, context_rope_cos, context_rope_sin, query_rope_cos, query_rope_sin,
            markov_row_indices, sampled_ids, sampled_ids, False,
            engram_sidecar_state=sidecar_state, check_engram_prefetch=True,
        )
        return state_tokens, state_meta, accepted_counts

    # Confirm decode_accept specializes with both bank status reads in the IR.
    accept_ir = str(_engram_accept_ir_case.specialize())
    assert "sidecar_state" in accept_ir

    @pl.jit
    def _engram_proposal_ir_case(
        slot_ids: pl.Tensor[[1], pl.INT32],
        generations: pl.Tensor[[1], pl.INT32],
        draft_ids: pl.Tensor[[1, 5], pl.INT32],
        proposal_probs: pl.Tensor[[1, 5 * 129280], pl.FP32],
        state_meta: pl.InOut[pl.Tensor[[1, 16 + 5 * 129280], pl.INT32]],
        sidecar_state: pl.Tensor[[32], pl.UINT64],
    ):
        store_proposal_probs(
            slot_ids, generations, state_meta, proposal_probs,
            engram_sidecar_state=sidecar_state, check_engram_prefetch=True,
        )
        store_greedy_proposal_probs(
            slot_ids, generations, state_meta, draft_ids,
            engram_sidecar_state=sidecar_state, check_engram_prefetch=True,
        )
        return state_meta

    assert "sidecar_state" in str(_engram_proposal_ir_case.specialize())

    @pl.jit
    def _engram_draft_commit_case(
        slot_ids: pl.Tensor[[1], pl.INT32],
        generations: pl.Tensor[[1], pl.INT32],
        draft_ids: pl.Tensor[[1, 5], pl.INT32],
        state_tokens: pl.InOut[pl.Tensor[[1, 6], pl.INT64]],
        state_meta: pl.InOut[pl.Tensor[[1, 16 + 5 * 129280], pl.INT32]],
        committed: pl.Out[pl.Tensor[[1], pl.INT32]],
        sidecar_state: pl.Tensor[[32], pl.UINT64],
    ):
        commit_drafts(
            slot_ids, generations, draft_ids, state_tokens, state_meta, committed, False,
            engram_sidecar_state=sidecar_state, check_engram_prefetch=True,
        )
        return state_tokens, state_meta, committed

    functions = {}
    exec(torch_codegen(_engram_draft_commit_case.specialize()), functions)
    run_case = functions["_engram_draft_commit_case"]

    def make_case(bank0, bank1, *, valid=1, generation=1, expected_generation=1):
        slot_ids = torch.tensor([0], dtype=torch.int32)
        generations = torch.tensor([expected_generation], dtype=torch.int32)
        draft_ids = torch.tensor([[101, 102, 103, 104, 105]], dtype=torch.int32)
        state_tokens = torch.tensor([[11, 12, 13, 14, 15, 16]], dtype=torch.int64)
        state_meta = torch.zeros((1, state.REJECTION_STATE_META_WIDTH), dtype=torch.int32)
        state_meta[0, state.STATE_VALID] = valid
        state_meta[0, state.STATE_GENERATION] = generation
        state_meta[0, state.STATE_ANCHOR] = 7
        state_meta[0, state.STATE_COMMITTED] = 7
        state_meta[0, state.STATE_DRAFT_COUNT] = 0
        state_meta[0, state.STATE_LIMIT] = 64
        state_meta[0, state.STATE_PROPOSAL_FORMAT] = state.PROPOSAL_POINT_MASS
        state_meta[0, state.STATE_PROPOSAL_START + 3] = 777
        committed = torch.zeros((1,), dtype=torch.int32)
        sidecar_state = torch.zeros((32,), dtype=torch.uint64)
        sidecar_state[STATUS_OFFSET] = bank0
        sidecar_state[STATUS_OFFSET + 1] = bank1

        tokens_before = state_tokens.clone()
        meta_before = state_meta.clone()
        run_case(
            slot_ids, generations, draft_ids,
            state_tokens, state_meta, committed, sidecar_state,
        )
        return state_tokens, state_meta, tokens_before, meta_before, committed

    # Any failed bank wait must leave draft tokens, draft count, and proposal metadata untouched.
    for bank0, bank1 in ((0, 0), (0, 1), (1, 0)):
        tokens, meta, tokens_before, meta_before, committed = make_case(bank0, bank1)
        assert torch.equal(tokens, tokens_before)
        assert torch.equal(meta, meta_before)
        assert committed.item() == 0

    # Existing live-slot and generation guards still block writes when both banks succeed.
    for kwargs in (dict(valid=0), dict(generation=1, expected_generation=2)):
        tokens, meta, tokens_before, meta_before, committed = make_case(1, 1, **kwargs)
        assert torch.equal(tokens, tokens_before)
        assert torch.equal(meta, meta_before)
        assert committed.item() == 0

    # Successful prefetch with both banks consumed commits draft tokens and draft count.
    tokens, meta, _, _, committed = make_case(1, 1)
    assert committed.item() == 1
    assert meta[0, state.STATE_DRAFT_COUNT].item() == 5
    assert tokens[0].tolist() == [11, 101, 102, 103, 104, 105]
