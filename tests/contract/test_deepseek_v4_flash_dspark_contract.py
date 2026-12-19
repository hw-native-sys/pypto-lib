# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""DSpark serving contracts for cache slots, parallel groups and expert placement."""

import ast
import inspect
import json
import sys
from importlib import import_module
from math import prod
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest


torch = pytest.importorskip("torch")

MODEL_DIR = Path(__file__).resolve().parents[2] / "models" / "deepseek_v4_flash_dspark"
sys.path.insert(0, str(MODEL_DIR))

from utils import block_table, pack_nz, state_slot_mapping


def _fused_target_arguments(tp, sequence=8):
    source = ast.parse((MODEL_DIR / "decode_fwd_dspark.py").read_text())
    forward = next(node for node in source.body
                   if isinstance(node, ast.FunctionDef) and node.name == "l2_decode_fwd_dspark")
    scope = next(node for node in forward.body if isinstance(node, ast.With)
                 and any(isinstance(child, ast.Call) and isinstance(child.func, ast.Name)
                         and child.func.id == "decode_fwd" for child in ast.walk(node)))
    call = next(node.value for node in scope.body
                if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Name) and node.value.func.id == "decode_fwd")
    statements = scope.body[:scope.body.index(next(node for node in scope.body
                                                  if isinstance(node, ast.Expr) and node.value is call))]
    assignments = [node for node in statements if isinstance(node, ast.Assign)]
    namespace = {node.id: 8 for node in ast.walk(ast.Module(body=assignments, type_ignores=[]))
                 if isinstance(node, ast.Name) and node.id.isupper()}
    namespace.update({
        "TP_SIZE": tp, "DECODE_BATCH": 64, "GROUP_DECODE_TOKENS": 64 * sequence,
        "LOCAL_DECODE_BATCH": 16, "LOCAL_DECODE_TOKENS": 16 * sequence,
        "DSPARK_STATE_LOCAL_BATCH": 16, "MAX_LOGIT_ROWS": 16 * sequence,
        "draft_batch": 16,
        "pl": SimpleNamespace(create_tensor=lambda shape, dtype: torch.empty(shape, dtype=dtype),
                              INT32=torch.int32, INT64=torch.int64, BF16=torch.bfloat16,
                              FP32=torch.float32),
    })
    for param in forward.args.args:
        namespace.setdefault(param.arg, object())
    for name in ("csa_cmp_block_table", "csa_idx_block_table", "hca_cmp_block_table"):
        namespace[name] = torch.arange(16 * 8, dtype=torch.int32).reshape(16, 8)
    exec(compile(ast.Module(body=assignments, type_ignores=[]), "fused_target_metadata", "exec"), namespace)
    target = ast.parse((MODEL_DIR / "decode_fwd.py").read_text())
    signature = next(node for node in target.body
                     if isinstance(node, ast.FunctionDef) and node.name == "_decode_fwd").args.args
    assert len(signature) == len(call.args)
    arguments = {param.arg: eval(compile(ast.Expression(arg), "target_argument", "eval"), namespace)
                 for param, arg in zip(signature, call.args, strict=True)}
    return arguments, namespace


@pytest.mark.parametrize("tp", [1, 2, 4])
@pytest.mark.parametrize("sequence", [6, 8])
def test_fused_target_metadata_preserves_speculative_window(tp, sequence) -> None:
    arguments, namespace = _fused_target_arguments(tp, sequence)
    group_batch = tp * 16
    group_tokens = group_batch * sequence
    group_token_names = (
        "position_ids", "swa_slot_mapping", "csa_cmp_freqs_cos", "csa_cmp_freqs_sin",
        "csa_ori_slot_mapping", "csa_cmp_slot_mapping", "csa_idx_slot_mapping",
        "csa_state_slot_mapping", "csa_inner_state_slot_mapping", "hca_ori_slot_mapping",
        "hca_cmp_slot_mapping", "hca_state_slot_mapping",
    )
    group_request_names = (
        "csa_compress_state_block_table", "csa_inner_compress_state_block_table",
        "hca_compress_state_block_table", "hca_cmp_freqs_cos", "hca_cmp_freqs_sin",
    )
    for name in group_token_names + group_request_names:
        actual = arguments[name]
        assert actual.shape[0] == (group_tokens if name in group_token_names else group_batch), name
        original = namespace[f"prepared_{name}"]
        assert actual.untyped_storage().data_ptr() == original.untyped_storage().data_ptr(), name
        assert original.shape[0] == (64 * sequence if name in group_token_names else 64), name
    for name in ("csa_cmp_block_table", "csa_idx_block_table", "hca_cmp_block_table",
                 "csa_kv_seq_lens", "hca_kv_seq_lens"):
        assert arguments[name].shape[0] == 16, name
    for name in ("input_ids", "position_ids_local", "freqs_cos", "freqs_sin",
                 "compressed_freqs_cos", "compressed_freqs_sin", "swa_indices", "swa_lens"):
        assert arguments[name].shape[0] == 16 * sequence, name
    assert arguments["position_ids"].shape[0] // arguments["hca_compress_state_block_table"].shape[0] == sequence
    assert arguments["position_ids"].shape[0] // arguments["csa_compress_state_block_table"].shape[0] == sequence


@pytest.mark.parametrize("tp", [1, 2, 4])
@pytest.mark.parametrize("start", [122, 250])
@pytest.mark.parametrize("sequence", [6, 8])
def test_fused_hca_boundary_keeps_request_state_isolated(tp, start, sequence) -> None:
    arguments, _ = _fused_target_arguments(tp, sequence)
    tokens = arguments["position_ids"].shape[0]
    batch = arguments["hca_compress_state_block_table"].shape[0]
    sequence = tokens // batch
    tree = ast.parse((MODEL_DIR / "decode_compressor_ratio128.py").read_text())
    golden = next(node for node in tree.body
                  if isinstance(node, ast.FunctionDef) and node.name == "golden_compressor")
    namespace = {
        "S": sequence, "D": 2, "OUT_DIM": 2, "HEAD_DIM": 2, "ROPE_HEAD_DIM": 2,
        "EPS": 1e-6, "COMPRESS_RATIO": 128, "COMPRESS_STATE_BLOCK_SIZE": 8,
        "CMP_STORAGE_BLOCK_SIZE": 1,
    }
    exec(compile(ast.Module(body=[golden], type_ignores=[]), "hca_golden", "exec"), namespace)
    pages_per_request = 17
    logical_pages = (start + sequence + 7) // 8
    table = torch.arange(logical_pages, dtype=torch.int32).remainder(pages_per_request).expand(batch, -1).clone()
    table += torch.arange(batch, dtype=torch.int32).unsqueeze(1) * pages_per_request
    state = torch.zeros(batch * pages_per_request, 8, 4)
    state.view(batch, pages_per_request, 8, 4)[..., :2] = torch.tensor([1.0, 1.0])
    positions = torch.arange(sequence, dtype=torch.int32).repeat(batch)
    state_slots = torch.full((tokens,), -1, dtype=torch.int64)
    cache_slots = torch.full((tokens,), -1, dtype=torch.int64)
    x = torch.ones(tokens, 2)
    active = (0, batch - 1)
    for request in active:
        rows = slice(request * sequence, (request + 1) * sequence)
        positions[rows] += start
        state_slots[rows] = request * pages_per_request * 8 + positions[rows].to(torch.int64) % (pages_per_request * 8)
        cache_slots[request * sequence + (127 - start % 128)] = request
        value = torch.tensor([float(request + 2), 1.0])
        state.view(batch, pages_per_request, 8, 4)[request, ..., :2] = value
        x[rows] = value
    original_state = state.clone()
    tensors = {
        "x": x, "kv": torch.full((tokens, 2), float("nan")),
        "compress_state_block_table": table, "position_ids": positions,
        "cmp_slot_mapping": cache_slots, "state_slot_mapping": state_slots,
        "compress_state": state, "wkv": torch.eye(2), "wgate": torch.zeros(2, 2),
        "ape": torch.zeros(128, 2), "norm_w": torch.ones(2),
        "cos": torch.ones(batch, 1), "sin": torch.zeros(batch, 1),
        "cmp_kv_cache": torch.full((batch, 1, 1, 2), float("nan")),
    }
    namespace["golden_compressor"](tensors)
    for request in active:
        value = x[request * sequence]
        expected = value * torch.rsqrt(value.square().mean() + 1e-6)
        torch.testing.assert_close(tensors["cmp_kv_cache"][request, 0, 0], expected)
        torch.testing.assert_close(tensors["kv"][request * sequence], expected)
    assert tensors["cmp_kv_cache"][1:-1].isnan().all()
    assert torch.equal(state[pages_per_request:-pages_per_request],
                       original_state[pages_per_request:-pages_per_request])


@pytest.mark.parametrize("batch", [4, 16, 64])
@pytest.mark.parametrize("sequence", [6, 8])
@pytest.mark.parametrize("tp", [1, 2, 4])
def test_output_projection_tile_fits_local_capacity(batch, sequence, tp) -> None:
    source = ast.parse((MODEL_DIR / "decode_o_proj.py").read_text())
    nodes = [
        node for node in source.body
        if (isinstance(node, ast.FunctionDef) and node.name == "_token_tile")
        or (isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "O_B_T_TILE" for target in node.targets))
    ]
    assert len(nodes) == 2
    local_tokens = batch * sequence // tp
    local_capacity = (local_tokens + 15) // 16 * 16
    namespace = {"TOKEN_TILE": 16, "LOCAL_T_PAD": local_capacity, "GROUP_T_PAD": tp * local_capacity}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "decode_o_proj_tiles", "exec"), namespace)
    tile = namespace["O_B_T_TILE"]
    assert local_capacity % tile == 0
    assert namespace["GROUP_T_PAD"] % tile == 0
    for active_rows in range(1, local_tokens + 1):
        padded_rows = (active_rows + tile - 1) // tile * tile
        assert padded_rows <= local_capacity


@pytest.mark.parametrize("tp", [1, 2, 4])
def test_markov_fixture_uses_composition_world_size(tp) -> None:
    source = ast.parse((MODEL_DIR / "dspark_markov.py").read_text())
    builder = next(node for node in source.body
                   if isinstance(node, ast.FunctionDef) and node.name == "build_tensor_specs")
    namespace = {
        "WORLD_SIZE": tp, "TP_SIZE": tp, "DSPARK_SUPPORTED_BATCHES": (4, 8, 12, 16),
        "DSPARK_QUERY_WIDTH": 7, "DSPARK_QUERY_PAD": 8, "D": 4096,
        "VOCAB": 129280, "VOCAB_PER_TP": 129280 // tp, "DSPARK_MARKOV_RANK": 256,
        "MAX_LOGIT_ROWS": 128, "LM_K_TILE": 256,
    }
    exec(compile(ast.Module(body=[builder], type_ignores=[]), "markov_fixture", "exec"), namespace)
    build = namespace["build_tensor_specs"]
    standalone = {spec.name: spec for spec in build(4, distributed=True)}
    composed = {spec.name: spec for spec in build(4, distributed=True, world_size=16)}
    assert all(spec.shape[0] == tp for spec in standalone.values())
    assert all(spec.shape[0] == 16 for spec in composed.values())
    assert composed["lm_head_weight"].shape == [16, 129280 // tp, 4096]
    hidden = composed["head_hidden"].create_tensor()
    assert hidden.shape == (16, 4, 7, 4096)
    assert not torch.equal(hidden[0], hidden[-1])
    assert composed["logit_row_indices"].create_tensor().shape == (16, 128)
    with pytest.raises(ValueError, match="positive multiple"):
        build(4, distributed=True, world_size=0)


@pytest.mark.parametrize("attention_tp,head_tp,world", [(1, 4, 16), (4, 4, 16), (2, 2, 8), (1, 8, 16)])
def test_lm_head_parallelism_is_independent(attention_tp, head_tp, world) -> None:
    config = _load_lm_head_config([
        "--tp", str(attention_tp), "--lm-head-tp", str(head_tp),
        "--ep", str(world), "--dp", str(world // attention_tp),
    ])
    assert config["TP_SIZE"] == head_tp
    assert config["WORLD_SIZE"] == world
    assert config["VOCAB_PER_TP"] == 129280 // head_tp


def _load_lm_head_config(argv):
    source = ast.parse((MODEL_DIR / "lm_head.py").read_text())
    start = next(i for i, node in enumerate(source.body)
                 if isinstance(node, ast.FunctionDef) and node.name == "_parse_int_argv")
    end = next(i for i, node in enumerate(source.body)
               if isinstance(node, ast.Assign)
               and any(isinstance(t, ast.Name) and t.id == "VOCAB_PER_TP" for t in node.targets))
    namespace = {
        "sys": SimpleNamespace(argv=["test", *argv]),
        "_TP_DEFAULT": 2, "_TP_CHOICES": (1, 2, 4, 8, 16), "VOCAB": 129280,
    }
    exec(compile(ast.Module(body=source.body[start:end + 1], type_ignores=[]), "head_config", "exec"), namespace)
    return namespace


def test_lm_head_standalone_and_composed_defaults() -> None:
    assert _load_lm_head_config(["--tp", "4", "--dp", "4"])["WORLD_SIZE"] == 16
    assert _load_lm_head_config(["--tp=4", "--ep=16"])["TP_SIZE"] == 4
    assert _load_lm_head_config([])["TP_SIZE"] == 2


@pytest.mark.parametrize("argv", [
    ["--lm-head-tp", "3"], ["--lm-head-tp", "0"],
    ["--lm-head-tp", "4", "--ep", "2"], ["--ep", "0"],
])
def test_lm_head_rejects_invalid_grouping(argv) -> None:
    with pytest.raises(ValueError):
        _load_lm_head_config(argv)


@pytest.mark.parametrize("filename,function", [("decode_fwd.py", "_decode_fwd"),
                                              ("prefill_fwd.py", "prefill_fwd")])
def test_target_lm_head_participation_is_not_gated_by_attention_activity(filename, function) -> None:
    source = ast.parse((MODEL_DIR / filename).read_text())
    forward = next(node for node in source.body if isinstance(node, ast.FunctionDef) and node.name == function)
    call = next(node.value for node in forward.body
                if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Name) and node.value.func.id == "lm_head")
    for rank in range(16):
        namespace = {"my_rank": rank, "LM_HEAD_TP_SIZE": 4}
        group = eval(compile(ast.Expression(call.args[-4]), "head_group", "eval"), namespace)
        local = eval(compile(ast.Expression(call.args[-3]), "head_rank", "eval"), namespace)
        assert (group, local) == (rank // 4 * 4, rank % 4)


@pytest.mark.parametrize("function", ["o_group_a2a", "o_proj_reduce_scatter"])
def test_singleton_output_projection_has_no_peer_credit_scope(function) -> None:
    source = ast.parse((MODEL_DIR / "decode_o_proj.py").read_text())
    kernel = next(node for node in source.body if isinstance(node, ast.FunctionDef) and node.name == function)
    guarded_scope = next(node for node in kernel.body if isinstance(node, ast.If)
                         and isinstance(node.test, ast.Compare) and isinstance(node.test.left, ast.Name)
                         and node.test.left.id == "TP_SIZE")
    for tp in (1, 2, 4):
        enabled = eval(compile(ast.Expression(guarded_scope.test), "peer_credit_guard", "eval"), {"TP_SIZE": tp})
        assert enabled == (tp > 1)
    assert any(isinstance(node, ast.keyword) and node.arg == "no_dep_args"
               for node in ast.walk(guarded_scope))


def test_prefill_logits_oracle_uses_head_group_not_attention_group() -> None:
    source = ast.parse((MODEL_DIR / "prefill_fwd.py").read_text())
    compare = next(node for node in source.body
                   if isinstance(node, ast.FunctionDef) and node.name == "logits_compare")
    namespace = {
        "TP_SIZE": 1, "LM_HEAD_TP_SIZE": 4, "MAX_LOGIT_ROWS": 1,
    }
    exec(compile(ast.Module(body=[compare], type_ignores=[]), "head_oracle", "exec"), namespace)
    weights = torch.arange(1, 17, dtype=torch.float32).view(16, 1, 1).expand(16, 16, 16).contiguous()
    hidden = torch.arange(1, 17, dtype=torch.float32).view(16, 1, 1).expand(16, 1, 16).contiguous()
    logits = torch.stack([torch.cat([
        weights[rank // 4 * 4 + shard] @ hidden[rank, 0] for shard in range(4)
    ]) for rank in range(16)]).unsqueeze(1)
    inputs = {
        "lm_head_weight": pack_nz(weights), "logit_row_indices": torch.zeros((16, 1), dtype=torch.int32),
        "query_start_loc": torch.tensor([[0, 1]] * 16),
    }
    assert namespace["logits_compare"](
        logits, None, inputs=inputs, actual_outputs={"x_out": hidden},
    )[0]
    logits[4, 0, 0] += 1
    assert not namespace["logits_compare"](
        logits, None, inputs=inputs, actual_outputs={"x_out": hidden},
    )[0]


class _PrefillBackend(ast.NodeTransformer):
    """Select the same compile-time window and retirement branches as the forward."""

    def __init__(self, moonep):
        self.moonep = moonep

    def visit_If(self, node):
        self.generic_visit(node)
        if isinstance(node.test, ast.Name) and node.test.id == "MOONEP_ENABLED":
            return node.body if self.moonep else node.orelse
        return node


@pytest.mark.parametrize("moonep,clear", [(False, "clear_prefill_moe_signals"), (True, "clear_moonep_signals")])
def test_prefill_head_waits_for_final_moe_retirement(moonep, clear) -> None:
    tree = ast.parse((MODEL_DIR / "prefill_fwd.py").read_text())
    function = next(node for node in tree.body
                    if isinstance(node, ast.FunctionDef) and node.name == "prefill_fwd")
    _PrefillBackend(moonep).visit(function)
    calls = {node.targets[0].id: node.value for node in function.body
             if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
             and isinstance(node.value, ast.Call)}
    retired = next(name for name, call in calls.items()
                   if isinstance(call.func, ast.Name) and call.func.id == clear)
    head = next(node.value for node in function.body
                if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Name) and node.value.func.id == "lm_head")
    ready = calls[head.args[-1].id]
    assert ast.unparse(ready.func) == "pl.system.task_dummy"
    deps = next(keyword.value for keyword in ready.keywords if keyword.arg == "deps")
    assert {node.id for node in deps.elts} == {retired, "final_norm_tid"}


def test_block_table_can_model_hca_deployment_request_slots() -> None:
    physical_blocks = 1088
    blocks_per_request = 17
    table = block_table(
        batch=2,
        table_blocks=blocks_per_request + 1,
        physical_blocks=physical_blocks,
        request_slots=64,
    )

    assert table.shape == (2, blocks_per_request + 1)
    assert table[0, :blocks_per_request].tolist() == [64 * block for block in range(blocks_per_request)]
    assert table[1, :blocks_per_request].tolist() == [64 * block + 1 for block in range(blocks_per_request)]
    assert table[0, blocks_per_request].item() == table[0, 0].item()
    assert set(table[0].tolist()).isdisjoint(table[1].tolist())


def test_block_table_request_slots_default_is_backward_compatible() -> None:
    default = block_table(batch=2, table_blocks=7, physical_blocks=32)
    explicit = block_table(batch=2, table_blocks=7, physical_blocks=32, request_slots=2)
    assert default.equal(explicit)


def test_block_table_rejects_fewer_request_slots_than_rows() -> None:
    with pytest.raises(ValueError, match="request_slots must be >= batch"):
        block_table(batch=2, table_blocks=7, physical_blocks=32, request_slots=1)


def test_prefill_csa_state_handoff_matches_decode_ring_across_wraps() -> None:
    block_size = 2
    storage_len = 16
    ring_pages = storage_len // block_size
    prefill_table = block_table(
        batch=1,
        table_blocks=268,
        physical_blocks=512,
        request_slots=64,
    )
    prefill_tables = prefill_table.unsqueeze(0).expand(4, -1, -1).clone()
    decode_tables = torch.full((4, 64, ring_pages), -1, dtype=torch.int32)
    decode_tables[:, 0].copy_(prefill_tables[:, 0, :ring_pages])

    for decode_start in range(512, 528):
        live_positions = torch.arange(
            decode_start - 8,
            decode_start + 8,
            dtype=torch.int64,
        ).unsqueeze(0).expand(4, -1)
        prefill_rows = state_slot_mapping(
            live_positions,
            prefill_tables[:, 0],
            state_block_size=block_size,
        )
        decode_rows = state_slot_mapping(
            live_positions % storage_len,
            decode_tables[:, 0],
            state_block_size=block_size,
        )

        assert torch.equal(decode_rows, prefill_rows)
        assert all(torch.unique(rank_rows).numel() == storage_len for rank_rows in decode_rows)


EPLB_HOST_PAIRS = (
    ("decode_fwd.py", "l3_decode_fwd", "l3_decode_fwd_eplb"),
    ("prefill_fwd.py", "l3_prefill_fwd", "l3_prefill_fwd_eplb"),
    ("decode_fwd_dspark.py", "l3_decode_fwd_dspark", "l3_decode_fwd_dspark_eplb"),
)
EPLB_PARAMETERS = ("eplb_mapping", "eplb_replicas", "eplb_load", "eplb_control")


class _NativePrefillWindows(ast.NodeTransformer):
    names = {
        "ep0": "recv_meta", "ep1": "recv_x", "ep2": "recv_aux", "ep3": "arrived",
        "ep4": "data_arrived", "ep5": "routed_y_buf", "ep6": "combine_arrived", "ep7": "stage_done",
    }

    def visit_Name(self, node):
        node.id = self.names.get(node.id, node.id)
        return node


class _RenameEplbPlaceholder(ast.NodeTransformer):
    def visit_Subscript(self, node):
        self.generic_visit(node)
        if (isinstance(node.value, ast.Name) and node.value.id in EPLB_PARAMETERS
                and isinstance(node.slice, ast.Name)):
            return ast.copy_location(ast.Name(id=node.value.id + "_ph", ctx=ast.Load()), node)
        return node


def _normalized_host_body(host, *, eplb_entry):
    """Reduce an entry body to the shared program: no docstring, no EPLB wiring."""
    body = [stmt for stmt in host.body
            if not (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant))]
    if eplb_entry:
        body = [_RenameEplbPlaceholder().visit(stmt) for stmt in body]
    else:
        placeholders = tuple(name + "_ph" for name in EPLB_PARAMETERS)
        body = [stmt for stmt in body
                if not (isinstance(stmt, ast.Assign) and isinstance(stmt.targets[0], ast.Name)
                        and stmt.targets[0].id in placeholders)]
    return ast.dump(ast.Module(body=body, type_ignores=[]), include_attributes=False)


@pytest.mark.parametrize("filename,legacy,eplb", EPLB_HOST_PAIRS)
def test_eplb_host_entry_is_the_legacy_entry_plus_the_eplb_abi(filename, legacy, eplb):
    tree = ast.parse((MODEL_DIR / filename).read_text())
    hosts = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    legacy_host, eplb_host = hosts[legacy], hosts[eplb]
    legacy_names = [arg.arg for arg in legacy_host.args.args]
    eplb_names = [arg.arg for arg in eplb_host.args.args]
    extra = [name for name in eplb_names if name not in legacy_names]
    assert set(extra) == set(EPLB_PARAMETERS)
    assert [name for name in eplb_names if name not in extra] == legacy_names
    shared = [arg for arg in eplb_host.args.args if arg.arg not in extra]
    assert [ast.unparse(arg) for arg in shared] == [ast.unparse(arg) for arg in legacy_host.args.args]
    if legacy == "l3_prefill_fwd":
        assert len(legacy_names) == 104 and len(eplb_names) == 108
        _PrefillBackend(moonep=False).visit(legacy_host)
        _NativePrefillWindows().visit(legacy_host)
    assert _normalized_host_body(legacy_host, eplb_entry=False) == _normalized_host_body(
        eplb_host, eplb_entry=True)


@pytest.fixture
def prefill_entry(monkeypatch):
    """Isolate the shape options that DSpark freezes during import."""
    import pypto

    monkeypatch.syspath_prepend(str(MODEL_DIR))
    names = {path.stem for path in MODEL_DIR.glob("*.py")}
    for name in names:
        monkeypatch.delitem(sys.modules, name, raising=False)
    if getattr(pypto, "__pypto_stub__", False):
        # The harness stub omits distributed annotations and the InCore and external kernel decorators.
        def jit(fn=None, **kwargs):
            if fn is None:
                return jit
            fn.param_names = list(inspect.signature(fn).parameters)
            return fn

        jit.inline = jit.incore = jit.host = jit.extern = jit
        language = MagicMock(jit=jit)
        monkeypatch.setattr(pypto, "language", language)
        monkeypatch.setitem(sys.modules, "pypto.language", language)
        monkeypatch.setitem(sys.modules, "pypto.language.distributed", language.distributed)

    def load(*flags, ep=2, module="prefill_fwd"):
        # Each call simulates a fresh serving process with a single frozen configuration.
        for name in names:
            sys.modules.pop(name, None)
        devices = ",".join(map(str, range(ep)))
        argv = [f"{module}.py", "--tp", "2", "--ep", str(ep), "-d", devices, *flags]
        monkeypatch.setattr(sys, "argv", argv)
        return import_module(module)

    try:
        yield load
    finally:
        for name in names:
            sys.modules.pop(name, None)


def _host_windows(entry, host_name="l3_prefill_fwd", *, moonep=False):
    """Read the ordered per-rank payloads without allocating any device buffers."""
    tree = ast.parse(Path(entry.__file__).read_text())
    host = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == host_name)
    windows = []
    _PrefillBackend(moonep).visit(host)
    for node in host.body:
        if not isinstance(node, ast.Assign):
            continue
        if not isinstance(node.value, ast.Call) or ast.unparse(node.value.func) != "pld.alloc_window_buffer":
            continue
        shape = eval(compile(ast.Expression(node.value.args[0]), "window_shape", "eval"), vars(entry))
        # The fused drafter also allocates raw byte buffers.
        dtype = next((kw.value.attr for kw in node.value.keywords if kw.arg == "dtype"), "opaque")
        windows.append((node.targets[0].id, shape, dtype))
    return windows


def test_moonep_host_matches_native_abi(prefill_entry):
    native = prefill_entry()
    entry = prefill_entry("--enable-moonep")
    from prefill_moonep import moonep_windows

    assert list(entry.l3_prefill_fwd.param_names) == list(native.l3_prefill_fwd.param_names)
    assert native.MOONEP_CONFIG is None
    expected = [(f"{name}_buf", shape, dtype) for name, shape, dtype in moonep_windows(entry.MOONEP_CONFIG)]
    shared = _host_windows(native)[8:]
    assert len(expected) == 8 and len(shared) == 10
    assert _host_windows(entry, moonep=True) == expected + shared
    assert _host_windows(native, "l3_prefill_fwd_eplb") == _host_windows(native)


@pytest.mark.parametrize("ep,comm,cache", [
    (2, 164_044_800, 1_083_544_960),
    (8, 619_431_936, 1_083_561_472),
    (16, 1_220_681_728, 1_083_583_488),
])
def test_moonep_window_payloads(prefill_entry, ep, comm, cache):
    entry = prefill_entry("--enable-moonep", ep=ep)
    from prefill_moonep import moonep_window_byte_breakdown, moonep_window_bytes

    assert moonep_window_byte_breakdown(entry.MOONEP_CONFIG) == (comm, cache)
    assert moonep_window_bytes(entry.MOONEP_CONFIG) == comm + cache


@pytest.mark.parametrize("ep,flag,message", [
    (2, "--enable-eplb", "MoonEP is incompatible"),
    (2, "--num-redundant-experts=2", "MoonEP is incompatible"),
    (16, "--experts-per-rank=32", "MoonEP gate width"),
])
def test_incompatible_layout_only_blocks_moonep(prefill_entry, ep, flag, message):
    entry = prefill_entry(flag, "--compile-only", ep=ep)
    assert entry.MOONEP_CONFIG is None
    with pytest.raises(ValueError, match=message):
        prefill_entry("--enable-moonep", flag, ep=ep)


def test_moonep_rejects_direct_eplb_entry(prefill_entry):
    entry = prefill_entry("--enable-moonep").l3_prefill_fwd_eplb
    assert len(entry.param_names) == 108
    for invoke in (entry, entry.compile):
        with pytest.raises(ValueError, match="MoonEP is incompatible"):
            invoke()


def test_moonep_rejects_explicit_eplb_specs(prefill_entry):
    entry = prefill_entry("--enable-moonep")
    with pytest.raises(ValueError, match="MoonEP is incompatible"):
        entry.build_tensor_specs(eplb=True)


@pytest.mark.parametrize("import_flags,cli_flags", [
    ([], ["--enable-moonep"]),
    (["--enable-moonep"], []),
    (["--enable-moon"], ["--enable-moon"]),
])
def test_prefill_checks_frozen_moonep(prefill_entry, monkeypatch, capsys, import_flags, cli_flags):
    entry = prefill_entry(*import_flags)
    monkeypatch.setattr(sys, "argv", [sys.argv[0], "--compile-only", *cli_flags])
    with pytest.raises(SystemExit) as error:
        entry.main()
    assert error.value.code == 2
    assert "--enable-moonep must match the import-time MoE backend" in capsys.readouterr().err


@pytest.mark.parametrize("moonep", [False, True])
def test_prefill_runtime_windows(prefill_entry, tmp_path, capsys, moonep):
    other = prefill_entry() if moonep else prefill_entry("--enable-moonep")
    other_windows = _host_windows(other, moonep=not moonep)
    flags = ["--enable-moonep"] if moonep else []
    entry = prefill_entry(*flags, "--runtime-dir", str(tmp_path))
    with pytest.warns(UserWarning, match="Cannot verify"):
        entry._check_runtime_windows(tmp_path, moonep=moonep)
    host = tmp_path / "orchestration" / "host_orch.py"
    host.parent.mkdir()
    sizes = {"INT8": 1, "BF16": 2, "INT32": 4, "FP32": 4}
    windows = _host_windows(entry, moonep=moonep)

    def write_host(layout, wrong_size=None, wrong_direction=None, *, bind_windows=True):
        specs = []
        bindings = []
        outputs = {"moonep_x_buf", "moonep_slot_w13_buf", "moonep_slot_w2_buf", "moonep_resident_table_buf"}
        outputs.update({"recv_meta_buf", "recv_x_buf", "recv_aux_buf"})
        for name, shape, dtype in layout:
            count = prod(shape) * sizes[dtype] + int(name == wrong_size)
            specs.append(f'CommBufferSpec(name="{name}__ssa_v0", dtype="opaque", count={count}, '
                         f'nbytes=(({count} + 63) // 64) * 64),')
            if not bind_windows:
                continue
            direction = "OUTPUT_EXISTING" if name in outputs else "INOUT"
            if name == wrong_direction:
                direction = "INPUT"
            bindings.append(f'args.add_tensor(comm.buffers["{name}__ssa_v0"].tensor(), TensorArgType.{direction})')
        host.write_text("\n".join(["buffers = [", *specs, "]", *bindings]))

    assert len(windows) == 18
    write_host(windows)
    metadata = tmp_path / "distributed_meta.json"

    def write_params(host):
        params = [{"name": name + "__ssa_v0"} for name in host.param_names]
        metadata.write_text(json.dumps({"params": params}))

    write_params(entry.l3_prefill_fwd_eplb)
    with pytest.raises(SystemExit):
        entry.main()
    assert "Host arguments do not match" in capsys.readouterr().err
    write_params(entry.l3_prefill_fwd)
    entry._check_runtime_windows(tmp_path, moonep=moonep)
    write_host(windows, bind_windows=False)
    with pytest.raises(SystemExit) as error:
        entry.main()
    assert error.value.code == 2
    assert "missing window directions" in capsys.readouterr().err
    wrong = "moonep_y_buf" if moonep else "recv_x_buf"
    write_host(windows, wrong_direction=wrong)
    with pytest.raises(SystemExit) as error:
        entry.main()
    assert error.value.code == 2
    expected = "INOUT" if moonep else "OUTPUT_EXISTING"
    assert f"{wrong} expected TensorArgType.{expected}, got TensorArgType.INPUT" in capsys.readouterr().err
    for layout, wrong_size, message in [
        (windows[:8], None, "do not match"),
        (other_windows, None, "do not match"),
        ([windows[1], windows[0], *windows[2:]], None, "out of order"),
        (windows[:-1], None, "do not match"),
        *((windows, name, name) for name, _, _ in windows),
    ]:
        write_host(layout, wrong_size)
        with pytest.raises(SystemExit) as error:
            entry.main()
        assert error.value.code == 2
        assert message in capsys.readouterr().err


@pytest.mark.parametrize("module", ["prefill_layer", "decode_fwd", "decode_fwd_dspark"])
def test_moonep_preserves_other_host_windows(prefill_entry, module):
    host = f"l3_{module}"
    native = _host_windows(prefill_entry(module=module), host)
    peer = prefill_entry("--enable-moonep", module=module)
    forward = import_module("prefill_fwd")
    assert forward.MOONEP_CONFIG is not None
    assert _host_windows(peer, host, moonep=True) == native


def test_moonep_conflict_is_local_to_prefill(prefill_entry):
    decode = prefill_entry("--enable-eplb", "--enable-moonep", module="decode_fwd")
    assert "eplb_load" in decode.l3_decode_fwd_eplb.param_names
    with pytest.raises(ValueError, match="MoonEP is incompatible"):
        import_module("prefill_fwd")
