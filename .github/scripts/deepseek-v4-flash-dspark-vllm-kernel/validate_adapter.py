# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Validate the DSpark handoff on host and against a native engine on eight NPUs."""

import hashlib
import json
import os
import runpy
import sys
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, replace
from datetime import timedelta
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import pytest
import torch
from config import NATIVE_DECODE
from dspark_handoff import capture_prompt_tail, native_cache_rows, validate_request_shape
from dspark_weights import (
    ResidentWeightBanks,
    V41NativeW13,
    pack_transposed_expert_weight,
)
from utils import pack_nz, unpack_nz


def test_unrelated_command_line_cannot_enable_single_request_hbg(monkeypatch):
    import config  # noqa: PLC0415

    monkeypatch.setattr(sys, "argv", ["other", "--native-single-request-hbg"])
    assert runpy.run_path(config.__file__)["NATIVE_SINGLE_REQUEST_HBG"] is False


@pytest.mark.parametrize("runtime", ["tmr", "hbg"])
def test_prepare_selects_single_request_hbg_only_for_its_own_compile(monkeypatch, tmp_path, runtime):
    import prepare  # noqa: PLC0415

    argv = ["prepare.py", "decode", "--runtime", runtime, "--output", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", argv)
    previous = prepare.config.NATIVE_SINGLE_REQUEST_HBG

    def compile_kernel(directory, phase, backend):
        assert (directory, phase) == (tmp_path / "decode", "decode")
        assert backend == ("host_build_graph" if runtime == "hbg" else "tensormap_and_ringbuffer")
        assert prepare.config.NATIVE_SINGLE_REQUEST_HBG is (runtime == "hbg")

    monkeypatch.setattr(prepare, "compile_kernel", compile_kernel)
    prepare.main()
    assert sys.argv is argv and prepare.config.NATIVE_SINGLE_REQUEST_HBG is previous


@pytest.mark.parametrize("max_tokens", [1, 2, 64])
def test_complete_prompt_supports_native_sample_and_decode(max_tokens):
    validate_request_shape(range(128), 128, max_tokens)


@pytest.mark.parametrize(
    ("prompt_length", "scheduled", "max_tokens"),
    [
        (127, 127, 1),
        (129, 129, 64),
        (128, 64, 64),
        (None, 128, 1),
        (128, 128, 0),
        (128, 128, 65),
        (128, 128, None),
    ],
)
def test_invalid_dspark_request_is_rejected_before_prefill(prompt_length, scheduled, max_tokens):
    prompt = None if prompt_length is None else range(prompt_length)
    with pytest.raises(ValueError, match="DSpark"):
        validate_request_shape(prompt, scheduled, max_tokens)


def _native_w13_params():
    from pypto.ir.param_info import _ParamInfo  # noqa: PLC0415
    from pypto.pypto_core import DataType  # noqa: PLC0415
    from pypto.pypto_core.ir import ParamDirection  # noqa: PLC0415

    return [_ParamInfo(name, ParamDirection.In, (1920, 1, 128), DataType.UINT8, "ND")
            for name in ("routed_w1", "routed_w3")]


@pytest.mark.parametrize(("case", "error"), [
    ("canonical", None), ("copy", "canonical artifact manifest"), ("owner", "request layout"),
    ("prompt", "request layout"), ("phase", "Expected the DSpark decode"), ("runtime", "runtime disagrees"),
    ("legacy", "rerun prepare.py"), ("wrong_platform", "Expected DSpark platform a2a3"),
    ("wrong_binary", "platform disagrees"), ("native", None), ("native_digest", "pinned native W13"),
    ("native_ssa", None), ("native_collision", "Duplicate compiled parameter"),
    ("native_runtime", "pinned native W13"), ("native_bank", "descriptor for routed_w3"),
    ("native_no_platform", "Expected DSpark platform a5"), ("native_as_a3", "request layout"),
])
def test_restore_uses_the_manifest_pinned_by_the_kernel_directory(tmp_path, monkeypatch, case, error):
    import dspark_kernel as artifacts  # noqa: PLC0415

    digest = "a" * 64
    environment = dict.fromkeys(("pypto", "runtime", "pto_isa", "ptoas", "device_toolchain"), digest)
    record = {
        "components": {"environment": environment, "source": digest, "specialization": digest},
        "required_files": ["kernel.bin"],
        "supported_execution_modes": ["kernel"],
    }
    slot = tmp_path / "slot"
    slot.mkdir()
    canonical = slot / "artifact_manifest.json"
    canonical.write_text(json.dumps(record))
    selected = tmp_path / "copy.json" if case == "copy" else canonical
    data = canonical.read_bytes()
    selected.write_bytes(data)
    pointer = dict(manifest=str(selected.relative_to(tmp_path)), sha256=hashlib.sha256(data).hexdigest(),
                   request=asdict(NATIVE_DECODE), phase="decode", runtime="host_build_graph")
    options = {}
    if case.startswith("native"):
        pointer["request"] = {
            "model": "DeepseekV41ForCausalLM", "ranks": 8, "cp_size": 1, "lm_head_tp_size": 1,
            "decode_batch": 16, "draft_tokens": 3, "engram_table_rows": [384006168, 384016682],
            "packed_routed_weights": False,
        }
        if case != "native_as_a3":
            options["native_w13_sha256"] = digest if case == "native_digest" else pointer["sha256"]
        if case != "native_no_platform":
            pointer["platform"] = "a5"
        if case == "native_runtime":
            pointer["runtime"] = "tensormap_and_ringbuffer"
    elif case == "wrong_platform":
        pointer["platform"] = "a5"
    elif case == "owner":
        pointer["request"]["owner_rank"] = 1
    elif case == "prompt":
        pointer["request"]["prompt_tokens"] = 127
    elif case == "phase":
        pointer["phase"] = "bootstrap"
    elif case == "legacy":
        pointer = [pointer["manifest"], pointer["sha256"]]
    (tmp_path / "kernel.json").write_text(json.dumps(pointer))
    lookup = SimpleNamespace(handle=SimpleNamespace(directory=slot))
    monkeypatch.setattr(artifacts.ArtifactStore, "lookup", lambda *args: lookup)
    restore = Mock()
    restore.return_value.platform = "a5" if case.startswith("native") or case == "wrong_binary" else "a2a3"
    if case.startswith("native"):
        params = _native_w13_params()
        if case == "native_bank":
            params[1] = replace(params[1], shape=(1920, 46080, 128))
        if case == "native_ssa":
            params = [replace(p, name=p.name + "__ssa_v12") for p in params]
        if case == "native_collision":
            params.append(replace(params[0], name="routed_w1__ssa_v0"))
        restore.return_value.metadata = SimpleNamespace(parameters=params, comm_context_bindings=())
    restore.return_value.runtime_name = "tensormap_and_ringbuffer" if case == "runtime" else "host_build_graph"
    monkeypatch.setattr(artifacts, "restore_artifact", restore)
    if error:
        with pytest.raises(ValueError, match=error):
            artifacts.load_dspark_kernel(tmp_path, tmp_path / "scratch", "decode", **options)
        if case not in {"runtime", "wrong_binary", "native_bank", "native_collision"}:
            restore.assert_not_called()
        if case != "runtime":
            restore.return_value.load.assert_not_called()
    else:
        actual = artifacts.load_dspark_kernel(tmp_path, tmp_path / "scratch", "decode", **options)
        assert actual is restore.return_value
        restore.return_value.load.assert_called_once_with()


@pytest.fixture
def native_w13_model(monkeypatch):
    # Synthetic addresses exercise descriptor construction without allocating any expert payloads.
    device = SimpleNamespace(type="npu", index=2)
    npu = SimpleNamespace(current_device=lambda: 2, is_current_stream_capturing=lambda: False)
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(get_npu_format=lambda w: w.fmt))
    layers = []
    placement = torch.full((384,), -1, dtype=torch.int32)
    placement[288:336] = torch.arange(48)
    for i in range(40):
        address = (i + 1) << 30
        storage = SimpleNamespace(data_ptr=lambda p=address: p, nbytes=lambda: 566231040)
        weight = SimpleNamespace(
            shape=(48, 2560, 4608), stride=lambda: (11796480, 1, 2560), dtype=torch.uint8, fmt=50,
            device=device, storage_offset=lambda: 0, data_ptr=storage.data_ptr, untyped_storage=lambda s=storage: s,
        )
        routed = SimpleNamespace(w13_weight=weight, _expert_map=placement.clone())
        layers.append(SimpleNamespace(mlp=SimpleNamespace(experts=SimpleNamespace(routed_experts=routed))))
    return SimpleNamespace(model=SimpleNamespace(layers=layers))


def test_native_w13_descriptors_cover_both_halves_and_retain_their_owners(native_w13_model):
    resident = V41NativeW13(native_w13_model, rank=6, local_rank=2)
    resident.verify()
    for projection, offset in ((1, 0), (3, 2304 * 16)):
        table = resident._table(projection)
        assert table.shape == (1920, 1, 128) and table.dtype == torch.uint8
        rows = table.view(torch.int64).reshape(40, 48, 16)
        for i, layer in enumerate(rows):
            assert layer[0, :4].tolist() == [((i + 1) << 30) + offset, 0x4453504B57313300 + projection, 566231040, i]
            assert layer.count_nonzero() == (4 if i else 3)
    experts = native_w13_model.model.layers[7].mlp.experts.routed_experts
    experts.w13_weight = SimpleNamespace(**vars(experts.w13_weight))
    with pytest.raises(RuntimeError, match="owner changed at layer 7"):
        resident.verify()


@pytest.mark.parametrize("case", ["stride", "format", "size", "device", "alias", "placement"])
def test_native_w13_rejects_incompatible_experts(native_w13_model, case):
    layers = native_w13_model.model.layers
    experts = layers[3].mlp.experts.routed_experts
    weight = experts.w13_weight
    if case == "stride":
        weight.stride = lambda: (11796480, 4608, 1)
    elif case == "format":
        weight.fmt = 29
    elif case == "size":
        weight.untyped_storage().nbytes = lambda: 566231039
    elif case == "device":
        weight.device = SimpleNamespace(type="npu", index=6)
    elif case == "alias":
        experts.w13_weight = layers[0].mlp.experts.routed_experts.w13_weight
    elif case == "placement":
        experts._expert_map[288] = 1
    with pytest.raises(ValueError, match="at layer 3"):
        V41NativeW13(native_w13_model, rank=6, local_rank=2)


def _kernel_metadata(args, suffix):
    from pypto.pypto_core import DataType  # noqa: PLC0415

    workspace = SimpleNamespace(name="workspace" + suffix, dtype=DataType.UINT8, shape=(8,))
    context = SimpleNamespace(name="context" + suffix)
    return SimpleNamespace(parameters=[*args, workspace, context], return_aliases=(),
                           comm_context_bindings=((len(args) + 1, len(args)),))


@pytest.mark.parametrize("suffix", ["", "__ssa_v0"])
def test_native_w13_kernel_binds_immutable_tables_outside_request_inputs(monkeypatch, native_w13_model, suffix):
    import dspark_kernel as kernel  # noqa: PLC0415

    params = [replace(p, name=p.name + suffix) for p in _native_w13_params()]
    metadata = _kernel_metadata([*params, SimpleNamespace(name="rank" + suffix)], suffix)
    artifact = SimpleNamespace(platform="a5", runtime_name="host_build_graph", metadata=metadata)
    state = Mock()
    state.require_config.return_value = SimpleNamespace(platform="a5", device_id=2)
    monkeypatch.setattr(kernel, "get_process_kernel_state", lambda: state)
    monkeypatch.setattr(kernel, "rank_local_stage", lambda *_: nullcontext())
    monkeypatch.setattr(kernel.dist, "get_rank", lambda _: 6)
    monkeypatch.setattr(kernel.dist, "get_world_size", lambda _: 8)
    window = Mock()
    window.as_torch_tensor.return_value = torch.ones(8)
    monkeypatch.setattr(kernel, "acquire_gloo_shmem_window", lambda **_: window)
    monkeypatch.setattr(torch.npu, "current_stream", Mock(), raising=False)
    tables = {"routed_w1": torch.ones(8), "routed_w3": torch.full((8,), 3)}
    monkeypatch.setattr(V41NativeW13, "device_tables", lambda _: tables)
    describe = Mock()
    monkeypatch.setattr(kernel, "describe_kernel_call", describe)
    monkeypatch.setattr(kernel.launch, "check_frame", Mock())
    monkeypatch.setattr(kernel.launch, "invoke", Mock())
    worker = kernel.DSparkRankKernel(artifact, object(), 2, language_model=native_w13_model)
    assert worker.inputs == {"rank"}
    assert worker.slots["workspace"].count_nonzero() == 0
    assert tables["routed_w1"].sum() == 8 and tables["routed_w3"].sum() == 24
    with pytest.raises(ValueError, match="unexpected"):
        worker.submit({"rank": 6, **tables})
    worker.submit({"rank": 6})
    args = describe.call_args.args[2]
    assert args[0] is tables["routed_w1"] and args[1] is tables["routed_w3"]
    assert args[2] == 6 and args[3] is worker.slots["workspace"]
    native_w13_model.model.layers[0].mlp.experts.routed_experts.w13_weight.data_ptr = lambda: 0
    with pytest.raises(RuntimeError, match="owner changed at layer 0"):
        worker.submit({"rank": 6})
    describe.assert_called_once()


@pytest.mark.parametrize("capture", [True, False])
def test_repeated_decode_submissions_reuse_the_recorded_graph(monkeypatch, capture):
    import dspark_decode as decode  # noqa: PLC0415

    adapter = decode.DSparkDecode.__new__(decode.DSparkDecode)
    adapter.capture_decode = capture
    adapter.replays = 0
    adapter.graph = None
    adapter.decode, adapter.state, adapter.group = Mock(), Mock(), object()
    adapter.values = {"accepted_counts": torch.zeros(1, dtype=torch.int32)}
    graph = Mock()
    monkeypatch.setattr(decode, "rank_local_stage", lambda *_: nullcontext())
    npu = SimpleNamespace(NPUGraph=lambda: graph, graph=lambda _: nullcontext(), synchronize=lambda: None)
    monkeypatch.setattr(decode.torch, "npu", npu, raising=False)

    adapter._submit_decode()
    adapter._submit_decode()
    adapter.close()
    assert adapter.decode.submit.call_count == (1 if capture else 2)
    assert graph.replay.call_count == adapter.replays == (2 if capture else 0)
    assert graph.reset.call_count == int(capture)
    adapter.state.close.assert_called_once()


@pytest.mark.parametrize("drafts", [3, 7])
def test_decode_uses_rank_local_serving_scratch_shapes(drafts):
    from dspark_inputs import scratch_shapes  # noqa: PLC0415
    from pypto_serving.model.deepseek_dspark.npu_runner import DSparkCacheLayout  # noqa: PLC0415

    layout = DSparkCacheLayout.for_ranks(8, tp_size=4, lm_head_tp_size=4, num_speculative_tokens=drafts)
    shapes = scratch_shapes(layout)
    rows = 16 * (drafts + 1)
    assert shapes["decode"]["hidden_workspace"] == [rows, 4096]
    assert shapes["bootstrap"]["query_group_position_ids"] == [4 * 16 * drafts]
    for key, expected in dict(initial_hidden=[rows, 4, 4096], head_hidden=[4, drafts, 4096],
                              draft_token_ids=[4, drafts], confidence_probs=[4, drafts]).items():
        assert shapes["bootstrap"][key] == shapes["decode"]["draft_" + key] == expected


@pytest.mark.parametrize(("rank", "first_slot"), [(0, 0), (3, -1), (4, -1), (7, -1)])
def test_single_request_host_layout_matches_the_compiled_owner(rank, first_slot):
    from dspark_inputs import decode_inputs  # noqa: PLC0415

    inputs = decode_inputs(rank)
    assert inputs["num_tokens_per_owner"].tolist() == [8, 0, 0, 0, 0, 0, 0, 0]
    assert inputs["group_state_slot_ids"][0].item() == (0 if rank < 4 else -1)
    assert inputs["state_slot_ids"][0].item() == first_slot
    assert inputs["hca_cmp_block_table"].shape == (16, 32)
    assert inputs["group_hca_cmp_block_table"].shape == (64, 32)


@pytest.mark.parametrize("rank", [2, 6])
def test_checkpoint_loader_uses_physical_expert_rank_and_tp_head_shard(tmp_path, rank):
    from dspark_inputs import load_checkpoint_weights  # noqa: PLC0415

    config = {"n_routed_experts": 8, "num_hash_layers": 1, "compress_ratios": [0, 4, 128]}
    (tmp_path / "config.json").write_text(json.dumps(config))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {}}))
    head = torch.arange(64).to(torch.bfloat16)[:, None].expand(64, 32).contiguous()
    global_weights = dict.fromkeys(("hc_head_fn", "hc_head_scale", "hc_head_base", "norm.weight"), torch.ones(1))
    global_weights.update({"head.weight": head, "embed.weight": head})
    placement = dict(ranks=8, tp_size=4, local_rank=rank, n_routed_experts=8)
    with patch("pypto_serving.model.deepseek_dspark.weight_loader.DSparkWeightStore", autospec=True) as store_type:
        store = store_type.return_value
        store.load_global_weights.return_value = global_weights
        store.load_drafter_weights.return_value.tensors = {"draft": torch.tensor([[rank]])}
        store.load_stacked_layer_weights.return_value.tensors = {"target": torch.tensor([[rank]])}
        boot, target = load_checkpoint_weights(tmp_path, rank, SimpleNamespace(ranks=8, tp_size=4, lm_head_tp_size=4))
        store.load_drafter_weights.assert_called_once_with(**placement)
        store.load_stacked_layer_weights.assert_called_once_with(
            **placement, num_hash_layers=1, compress_ratios=[0, 4, 128], include_routed_weights=False
        )
    assert boot["draft"].tolist() == target["target"].tolist() == [rank]
    assert torch.equal(unpack_nz(boot["lm_head_weight"]), head[32:48])


def _rope_inputs():
    return {"swa_rope_cos_table": torch.zeros(1), "swa_rope_sin_table": torch.ones(1)}


def _cpu_handoff_adapter(group, rank):
    import dspark_decode as decode  # noqa: PLC0415

    adapter = object.__new__(decode.DSparkDecode)
    adapter.group, adapter.rank, adapter.device = group, rank, torch.device("cpu")
    adapter.shapes = {"bootstrap": {"num_sampled": [4]}}
    experts = dict.fromkeys(decode.ROUTED_BANKS, torch.zeros(1))
    keys = {"draft_block_tables", "swa_rope_cos_table", "swa_rope_sin_table", *experts}
    adapter.decode = SimpleNamespace(
        inputs=keys, info=dict.fromkeys(keys, SimpleNamespace(layout="ND", shape=(1,)))
    )
    adapter.boot_values = dict.fromkeys(
        ("embedding_weight", "lm_head_weight", "state_tokens"), torch.zeros(1)
    )
    adapter.boot_values["block_tables"] = torch.zeros(1, dtype=torch.int32)
    adapter.bootstrap = Mock()
    adapter.bootstrap.info = {"sampled_ids": SimpleNamespace(shape=(128, 8))}
    adapter.bootstrap.submit.side_effect = lambda values: values["block_tables"].fill_(7)
    adapter.banks = Mock()
    adapter.banks.load.return_value = {}

    def allocate_state(phase, kernel, values):
        if phase == "decode":
            for key in ("state_meta", "state_tokens"):
                values[key] = torch.empty_like(adapter.boot_values[key])

    adapter.static_inputs = {}
    adapter._bind_inputs(adapter.decode, adapter.static_inputs, _rope_inputs())
    adapter._allocate_state = allocate_state
    return adapter, experts


def test_decode_borrows_bootstrap_page_table(monkeypatch):
    import dspark_decode as decode  # noqa: PLC0415

    adapter, experts = _cpu_handoff_adapter(None, 0)
    monkeypatch.setattr(decode, "rank_local_stage", lambda *_: nullcontext())
    monkeypatch.setattr(torch, "npu", SimpleNamespace(synchronize=lambda: None), raising=False)
    adapter.start(torch.zeros(1), 0, {}, experts)
    assert adapter.values["draft_block_tables"] is adapter.boot_values["block_tables"]
    assert adapter.values["draft_block_tables"].item() == 7


def _exercise_handoff_failure(rank, rendezvous, phase):
    import dspark_kernel as kernel  # noqa: PLC0415
    import torch.distributed as dist  # noqa: PLC0415

    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=30)
    )
    try:
        if phase == "weights":
            adapter, experts = _cpu_handoff_adapter(dist.group.WORLD, rank)
            if rank == 1:
                adapter.banks.load.side_effect = OSError("missing shard")
            with patch.object(torch, "npu", SimpleNamespace(synchronize=lambda: None), create=True):
                with pytest.raises(
                    RuntimeError,
                    match="load DSpark decode weights and state failed on rank 1: OSError: missing shard",
                ):
                    adapter.start(torch.zeros(1), 0, {}, experts)
            adapter.bootstrap.submit.assert_called_once()
            assert not hasattr(adapter, "values")
            return
        state = Mock()
        if rank == 1:
            state.ensure_callable.side_effect = ValueError("bad kernel")
        with (
            patch.object(kernel, "get_process_kernel_state", return_value=state),
            patch.object(
                kernel, "acquire_gloo_shmem_window", side_effect=AssertionError("entered SHMEM")
            ) as window,
            torch.inference_mode(),
        ):
            with pytest.raises(
                RuntimeError, match="register DSpark kernel failed on rank 1: ValueError: bad kernel"
            ):
                metadata = _kernel_metadata([], "")
                kernel.DSparkRankKernel(SimpleNamespace(platform="a2a3", metadata=metadata), dist.group.WORLD, rank)
            window.assert_not_called()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("phase", ["register", "weights"])
def test_peer_failure_stops_both_ranks_before_the_next_collective(tmp_path, phase):
    torch.multiprocessing.spawn(_exercise_handoff_failure, ((tmp_path / "gloo").as_uri(), phase), nprocs=2)


def _exercise_submission(rank, rendezvous):
    import dspark_decode as decode  # noqa: PLC0415
    import dspark_kernel as kernel  # noqa: PLC0415
    import torch.distributed as dist  # noqa: PLC0415

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=30))
    try:
        group = dist.group.WORLD
        npu = Mock()
        npu.is_current_stream_capturing.return_value = False
        gather = dist.all_gather_object

        @contextmanager
        def recording(graph):
            npu.is_current_stream_capturing.return_value = True
            try:
                with (
                    patch.object(dist, "all_gather_object", side_effect=AssertionError("Gloo during capture")),
                    patch.object(dist, "all_reduce", side_effect=AssertionError("Gloo during capture")),
                ):
                    yield
            finally:
                npu.is_current_stream_capturing.return_value = False

        npu.graph = recording
        metadata = _kernel_metadata([SimpleNamespace(name="rank__ssa_v1")], "__ssa_v1")
        artifact = SimpleNamespace(platform="a2a3", metadata=metadata)
        with (
            patch.object(torch, "npu", npu, create=True),
            patch.object(kernel, "get_process_kernel_state"),
            patch.object(kernel, "acquire_gloo_shmem_window"),
            patch.object(kernel, "describe_kernel_call") as describe,
            patch.object(kernel.launch, "check_frame") as check,
            patch.object(kernel.launch, "invoke") as invoke,
        ):
            worker = kernel.DSparkRankKernel(artifact, group, rank)
            worker.native_w13 = Mock()
            values = {"rank": rank}
            for failure in ("inputs", "owner", "describe", "frame"):
                for name, operation in (("owner", worker.native_w13.verify), ("describe", describe), ("frame", check)):
                    operation.side_effect = ValueError(name) if rank == 1 and failure == name else None
                message = "Invalid DSpark arguments" if failure == "inputs" else failure
                with pytest.raises(RuntimeError, match=f"rank 1: ValueError: {message}"):
                    worker.submit({} if rank == 1 and failure == "inputs" else values)
                invoke.assert_not_called()
            check.side_effect = None
            worker.submit(values)
            invoke.assert_called_once_with(artifact, describe.return_value, worker.config)

            adapter = object.__new__(decode.DSparkDecode)
            adapter.group, adapter.decode, adapter.values = group, worker, values
            adapter.state, adapter.graph, adapter.replays, adapter.capture_decode = Mock(), None, 0, True
            describe.side_effect = ValueError("recording") if rank == 1 else None
            with pytest.raises(RuntimeError, match="rank 1: ValueError: recording"):
                adapter._submit_decode()
            assert adapter.graph is None and adapter.replays == 0
            npu.NPUGraph.return_value.replay.assert_not_called()
            describe.side_effect = None
            adapter._submit_decode()
            with patch.object(dist, "all_gather_object", wraps=gather) as collective:
                adapter._submit_decode()
                collective.assert_not_called()
            assert adapter.graph.replay.call_count == adapter.replays == 2
    finally:
        dist.destroy_process_group()


def test_submission_agrees_before_eager_launch_or_first_replay(tmp_path):
    torch.multiprocessing.spawn(_exercise_submission, ((tmp_path / "submit").as_uri(),), nprocs=2)


def _exercise_execution_failure(rank, rendezvous, phase, failure):
    import dspark_kernel as kernel  # noqa: PLC0415
    import torch.distributed as dist  # noqa: PLC0415

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=15))
    try:
        group = dist.group.WORLD
        for failed_rank in (0, 1):
            adapter, experts = _cpu_handoff_adapter(group, rank)
            worker = object.__new__(kernel.DSparkRankKernel)
            worker.group, worker.config, worker.artifact, worker._prepare = group, Mock(), Mock(), Mock()
            worker.info = adapter.bootstrap.info
            if phase == "bootstrap":
                adapter.bootstrap = worker
            else:
                adapter.decode, adapter.values, adapter.replays = worker, {}, 0
                adapter.capture_decode, adapter.graph = phase == "replay", Mock()
            npu = Mock()
            npu.is_current_stream_capturing.return_value = False
            with (
                patch.object(torch, "npu", npu, create=True),
                patch.object(kernel.launch, "check_frame"),
                patch.object(kernel.launch, "invoke") as invoke,
                patch.object(dist, "broadcast_object_list", side_effect=AssertionError("read after failure")),
                torch.inference_mode(),
            ):
                launch = adapter.graph.replay if phase == "replay" else invoke
                message = f"{phase} {failure}"
                if rank == failed_rank:
                    operation = launch if failure == "launch" else npu.synchronize
                    operation.side_effect = OSError(message)
                with pytest.raises(RuntimeError, match=f"rank {failed_rank}: OSError: {message}"):
                    if phase == "bootstrap":
                        adapter.start(torch.zeros(1), 0, {}, experts)
                    else:
                        adapter.step()
                adapter.banks.load.assert_not_called()
                assert launch.call_count == 1
                assert npu.synchronize.call_count == int(failure == "sync")
            dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("phase", ["bootstrap", "eager", "replay"])
@pytest.mark.parametrize("failure", ["sync", "launch"])
def test_launch_and_sync_failures_stop_both_ranks_before_next_stage(tmp_path, phase, failure):
    args = ((tmp_path / "execution").as_uri(), phase, failure)
    torch.multiprocessing.spawn(_exercise_execution_failure, args, nprocs=2)


def _exercise_result_broadcast(rank, rendezvous):
    import dspark_decode as decode  # noqa: PLC0415
    import torch.distributed as dist  # noqa: PLC0415

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=15))
    try:
        adapter = object.__new__(decode.DSparkDecode)
        adapter.rank, adapter.group = rank, dist.group.WORLD
        adapter._submit_decode = Mock()
        adapter.values = {}
        with patch.object(torch, "npu", SimpleNamespace(synchronize=lambda: None), create=True):
            for count in (1, 8):
                if rank == 0:
                    adapter.values = {"accepted_counts": torch.tensor([count]),
                                      "accepted_token_ids": torch.arange(8).view(1, 8)}
                assert adapter.step() == list(range(count))
            if rank == 0:
                ids = MagicMock()
                ids.__getitem__.return_value.cpu.side_effect = OSError("result copy failed")
                adapter.values = {"accepted_counts": torch.ones(1), "accepted_token_ids": ids}
            with pytest.raises(RuntimeError, match="rank 0: OSError: result copy failed"):
                adapter.step()
            for count in (0, 9):
                if rank == 0:
                    adapter.values["accepted_counts"] = torch.tensor([count])
                with pytest.raises(RuntimeError, match=f"invalid acceptance count {count}"):
                    adapter.step()
            dist.barrier()
    finally:
        dist.destroy_process_group()


def test_decode_result_or_owner_read_failure_reaches_both_ranks(tmp_path):
    torch.multiprocessing.spawn(_exercise_result_broadcast, ((tmp_path / "gloo").as_uri(),), nprocs=2)


class _Layer(torch.nn.Module):
    def forward(self, values):
        return values, None


@pytest.mark.parametrize(
    ("partitioned", "rank", "first", "selected"),
    [(True, 0, 1, []), (True, 1, 1, [0]), (False, 0, 1, [1])],
)
def test_tail_captures_only_live_positions_and_removes_hooks(monkeypatch, partitioned, rank, first, selected):
    module = ModuleType("vllm_ascend.ascend_forward_context")
    monkeypatch.setattr(
        module,
        "get_forward_context",
        lambda: SimpleNamespace(flash_comm_v1_enabled=partitioned),
        raising=False,
    )
    monkeypatch.setitem(sys.modules, module.__name__, module)
    layers = torch.nn.ModuleList([_Layer() for _ in range(4)])
    # For a 129-token prompt the retained interval starts at absolute position 1.
    rows = 1 if partitioned else 2
    values = torch.arange(rows * 4, dtype=torch.float32).reshape(rows, 2, 2)
    with capture_prompt_tail(
        layers, (1, 2, 3), prompt_length=129, chunk_start=0, chunk_length=2, tp_rank=rank
    ) as shard:
        for i, layer in enumerate(layers):
            layer(values + i)
    expected = torch.cat([(values + i).mean(1)[selected] for i in [1, 2, 3]], dim=-1)
    assert shard.first_position == first
    torch.testing.assert_close(shard.hidden(), expected.to(torch.bfloat16), rtol=0, atol=0)
    for layer in layers:
        layer(values)
    assert len(shard.layers) == 3


@pytest.mark.parametrize("length", [3, 4, 127, 128, 129])
@pytest.mark.parametrize("ratio", [1, 4, 128])
def test_native_handoff_retains_live_history_and_only_complete_compressed_rows(ratio, length):
    table = torch.arange(18, 0, -1)
    # Distinct physical pages and tensor identities expose mistaken logical-page and cache-index choices.
    base = torch.arange(19 * 8).reshape(19, 8, 1)
    caches = tuple(base + 512 * i for i in range(6))
    tables = [torch.roll(table, i) for i in range({1: 1, 4: 5, 128: 3}[ratio])]
    rows = native_cache_rows(ratio, caches, tables, prompt_length=length)
    expected = {"raw_kv_pool": (1, -1, range(max(0, length - 128), length))}
    if ratio != 1:
        prefix = "csa" if ratio == 4 else "hca"
        complete = range(length // ratio)
        history = range(max(0, length - (8 if ratio == 4 else 128)), length)
        expected[prefix + "_cmp_kv"] = (0, 0, complete)
        expected[prefix + "_compress_state"] = (2, 1, history)
        if ratio == 4:
            expected.update(
                csa_inner_compress_state=(3, 2, history),
                csa_idx_kv_cache=(4, 3, complete),
                csa_idx_kv_scale=(5, 3, complete),
            )
    assert {r.pool for r in rows} == expected.keys()
    for row in rows:
        i, j, selected = expected[row.pool]
        assert row.first_position == selected.start
        assert len(row.values) == len(selected)
        assert row.values.flatten().tolist() == [
            int(caches[i][tables[j][pos // 8], pos % 8, 0]) for pos in selected
        ]
    # Simulate vLLM recycling a cache page for another request after prefill.
    caches[1].zero_()
    assert rows[0].values.count_nonzero() == len(rows[0].values)


@pytest.mark.parametrize(("start", "count"), [(0, 0), (1, 2), (7, 4), (3, 8), (5, 11)])
def test_native_cache_copy_writes_only_live_ring_rows(start, count):
    from dspark_handoff import NativeCacheRows  # noqa: PLC0415

    pool = torch.full((4, 4, 2), -1, dtype=torch.float32)
    expected = pool.clone()
    values = torch.arange(count * 2, dtype=torch.int32).reshape(count, 2)
    for offset, row in enumerate(values):
        position = (start + offset) % 8
        expected[1 + position // 4, position % 4] = row
    NativeCacheRows("pool", start, values).copy_into(pool[1:3])
    assert torch.equal(pool, expected)


def test_native_cache_reuses_row_indices_only_for_matching_tables_and_pool_geometry(monkeypatch):
    import dspark_handoff as handoff  # noqa: PLC0415

    mapping = Mock(wraps=handoff.paged_slot_mapping)
    monkeypatch.setattr(handoff, "paged_slot_mapping", mapping)
    cache = torch.arange(16).reshape(4, 4, 1)
    tables = torch.tensor([2, 1, 3])
    indices = {}

    def read(pool, table):
        row, = native_cache_rows(1, (None, pool), [table], prompt_length=5, indices=indices)
        return row.values.flatten().tolist()

    assert read(cache, tables[:2]) == [8, 9, 10, 11, 4]
    assert read(cache + 100, tables[:2]) == [108, 109, 110, 111, 104]
    assert mapping.call_count == 1

    assert read(cache, tables[::2]) == [8, 9, 10, 11, 12]
    assert read(cache, torch.tensor([1, 2])) == [4, 5, 6, 7, 8]
    assert mapping.call_count == 3
    with pytest.raises(ValueError, match="Unallocated native cache page"):
        read(cache[:2], tables[:2])


def test_native_handoff_rejects_padding_pages_in_live_history():
    cache = torch.zeros(2, 4, 1)
    with pytest.raises(ValueError, match="Unallocated native cache page"):
        native_cache_rows(1, (None, cache), [torch.tensor([0])], prompt_length=1)


def test_weight_bank_handoff_reuses_resident_tensors():
    small = torch.arange(8, dtype=torch.int8)
    large = torch.arange(256, dtype=torch.int32)
    tensors = {"small": small, "large": large}
    uploads = []

    def upload(tensor):
        uploads.append(tensor.numel())
        return tensor.clone()

    banks = ResidentWeightBanks(tensors, frozenset({"large"}), torch.device("cpu"), upload)
    assert banks.load(0) == {}
    budget = small.nbytes
    assert banks.load(budget - 1) == {}
    first = banks.load(budget)
    assert set(first) == {"small"}
    assert uploads == []
    assert set(banks.pending) == {"large"}
    result = banks.load()
    assert result["small"] is first["small"]
    torch.testing.assert_close(result["small"], small)
    torch.testing.assert_close(result["large"], large)
    assert banks.load()["large"] is result["large"]
    assert uploads == [256]


def test_physical_view_rejects_bytes_past_a_sliced_tensor():
    from dspark_weights import physical_byte_view  # noqa: PLC0415

    data = torch.empty(16, dtype=torch.int16)[4:]
    with pytest.raises(ValueError, match="exceeds the owning allocation"):
        physical_byte_view(data, 1, data.nbytes)


@pytest.mark.parametrize("split_gate_up", [False, True])
def test_pack_transposed_experts_matches_physical_nz_tiles(split_gate_up):
    generator = torch.Generator().manual_seed(7)
    native = torch.randint(-128, 128, (2, 64, 96), dtype=torch.int8, generator=generator)
    for projection in native.chunk(2, dim=2) if split_gate_up else (native,):
        logical = projection.transpose(1, 2)
        packed = pack_transposed_expert_weight(projection).view(torch.int8).reshape(logical.shape)
        assert torch.equal(unpack_nz(packed), logical)


@pytest.mark.parametrize("shape", [(2, 64), (2, 65, 48), (2, 64, 47), (0, 64, 48)])
def test_pack_transposed_experts_rejects_invalid_shapes(shape):
    with pytest.raises(ValueError):
        pack_transposed_expert_weight(torch.empty(shape, dtype=torch.int8))


@pytest.mark.skipif(not os.getenv("PYPTO_DSPARK_NZ_TEST"), reason="requires an allocated A3 NPU")
def test_native_expert_weights_and_nz_staging():
    import torch_npu  # noqa: PLC0415
    from dspark_weights import (  # noqa: PLC0415  # noqa: PLC0415
        PackedNZStager,
        consume_native_expert_weights,
        pack_transposed_expert_weight,
        upload_packed_nz,
    )

    torch_npu.npu.set_device(0)
    torch_npu.npu.config.allow_internal_format = True
    cases = []
    for dtype in (torch.int8, torch.bfloat16):
        logical = (torch.arange(2 * 32 * 64).reshape(2, 32, 64) % 127).to(dtype)
        cases.append({"logical": logical, "packed": pack_nz(logical)})
    for case in cases:
        actual = upload_packed_nz(case["packed"], torch.device("npu:0"))
        assert torch_npu.get_npu_format(actual) == 29
        assert torch.equal(actual.cpu(), case["logical"])
        print(f"Native NZ physical upload passed: {case['logical'].dtype}", flush=True)
    device = torch.device("npu:0")
    for chunk_bytes in (cases[0]["packed"].nbytes, 768):
        stager = PackedNZStager(device, chunk_bytes)
        for case in (*cases, *reversed(cases)):
            actual = stager.upload(case["packed"])
            assert torch_npu.get_npu_format(actual) == 29
            assert torch.equal(actual.cpu(), case["logical"])
    print("Staged NZ upload passed exact, partial, and reused-buffer cases", flush=True)
    for case in cases:
        if case["logical"].dtype == torch.int8:
            logical = case["logical"].to(device)
            fused = torch.cat((logical, -logical), dim=1).transpose(1, 2).contiguous()
            native = torch_npu.npu_format_cast(fused, 29)
            gate, up = torch_npu.npu_format_cast(native, 2).chunk(2, dim=-1)
            for projection, expected in ((gate, case["packed"]), (up, -case["packed"])):
                actual = pack_transposed_expert_weight(projection)
                assert torch.equal(actual.cpu(), expected.reshape(-1).view(torch.uint8))
            gates = [case["logical"], case["logical"].flip(0)]
            ups = [-x for x in gates]
            downs = [x.transpose(1, 2).contiguous() for x in gates]
            native_down = [
                torch_npu.npu_format_cast(x.transpose(1, 2).contiguous().to(device), 29) for x in downs
            ]
            native_gate_up = [
                torch_npu.npu_format_cast(torch.cat((g, u), 1).transpose(1, 2).contiguous().to(device), 29)
                for g, u in zip(gates, ups, strict=True)
            ]
            banks = consume_native_expert_weights(native_down, native_gate_up)
            assert not native_down and not native_gate_up
            for key, source in (("routed_w1", gates), ("routed_w2", downs), ("routed_w3", ups)):
                assert torch_npu.get_npu_format(banks[key]) == 29
                assert torch.equal(banks[key].cpu(), torch.cat(source))
    print("Native expert conversion passed layer order, gate/up split, and physical NZ checks", flush=True)
