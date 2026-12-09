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
import subprocess
import sys
from datetime import timedelta
from types import ModuleType, SimpleNamespace

from unittest.mock import Mock, patch

import pytest
import torch

from models.deepseek_v4_flash_dspark.kernel_mode.cache import native_cache_rows
from models.deepseek_v4_flash_dspark.kernel_mode.prefill import capture_prompt_tail, validate_request_shape
from models.deepseek_v4_flash_dspark.kernel_mode.weights import (
    ResidentWeightBanks,
    pack_transposed_expert_weight,
)

from models.deepseek_v4_flash_dspark.utils import pack_nz, unpack_nz


@pytest.mark.parametrize("use_copy", [False, True], ids=["canonical", "copy"])
def test_restore_uses_the_manifest_pinned_by_the_bundle(tmp_path, monkeypatch, use_copy):
    from models.deepseek_v4_flash_dspark.kernel_mode import artifacts  # noqa: PLC0415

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
    selected = tmp_path / "copy.json" if use_copy else canonical
    data = canonical.read_bytes()
    selected.write_bytes(data)
    (tmp_path / "kernel.json").write_text(
        json.dumps([str(selected.relative_to(tmp_path)), hashlib.sha256(data).hexdigest()])
    )
    lookup = SimpleNamespace(handle=SimpleNamespace(directory=slot))
    monkeypatch.setattr(artifacts.ArtifactStore, "lookup", lambda *args: lookup)
    restore = Mock()
    monkeypatch.setattr(artifacts, "restore_artifact", restore)
    if use_copy:
        with pytest.raises(ValueError, match="canonical artifact manifest"):
            artifacts.load_dspark_kernel(tmp_path, tmp_path / "scratch")
        restore.assert_not_called()
    else:
        assert artifacts.load_dspark_kernel(tmp_path, tmp_path / "scratch") is restore.return_value
        restore.return_value.load.assert_called_once_with()


def _exercise_handoff_failure(rank, rendezvous, phase):
    import torch.distributed as dist  # noqa: PLC0415

    from models.deepseek_v4_flash_dspark.kernel_mode import kernel  # noqa: PLC0415

    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=30)
    )
    try:
        if phase == "weights":
            from models.deepseek_v4_flash_dspark.kernel_mode.decode import DSparkDecode  # noqa: PLC0415

            from models.deepseek_v4_flash_dspark.kernel_mode.inputs import ROUTED_BANKS  # noqa: PLC0415

            adapter = object.__new__(DSparkDecode)
            adapter.group, adapter.rank, adapter.device = dist.group.WORLD, rank, torch.device("cpu")

            experts = dict.fromkeys(ROUTED_BANKS, torch.zeros(1))
            adapter.target_shapes = dict.fromkeys(ROUTED_BANKS, [1])
            adapter.bootstrap, adapter.decode = Mock(), SimpleNamespace(inputs=set())
            adapter.boot_values = dict.fromkeys(
                ("embedding_weight", "lm_head_weight", "state_tokens"), torch.zeros(1)
            )
            adapter._load_file = lambda _, values, name: values.update(
                swa_rope_cos_table=None, swa_rope_sin_table=None
            )
            adapter._allocate_state = lambda _, kernel, values: values.update(
                state_meta=torch.zeros(1), state_tokens=torch.zeros(1)
            )
            adapter.banks = Mock()
            adapter.banks.load.return_value = {}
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
            patch.object(kernel, "_communication_templates", return_value={}),
            patch.object(kernel, "get_process_kernel_state", return_value=state),
            patch.object(
                kernel, "acquire_gloo_shmem_window", side_effect=AssertionError("entered SHMEM")
            ) as window,
            torch.inference_mode(),
        ):
            with pytest.raises(
                RuntimeError, match="register DSpark kernel failed on rank 1: ValueError: bad kernel"
            ):
                kernel.DSparkRankKernel(Mock(), dist.group.WORLD, rank)
            window.assert_not_called()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("phase", ["register", "weights"])
def test_peer_failure_stops_both_ranks_before_the_next_collective(tmp_path, phase):
    torch.multiprocessing.spawn(_exercise_handoff_failure, ((tmp_path / "gloo").as_uri(), phase), nprocs=2)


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
        assert row.positions.tolist() == list(selected)
        assert row.values.flatten().tolist() == [
            int(caches[i][tables[j][pos // 8], pos % 8, 0]) for pos in selected
        ]
    # Simulate vLLM recycling a cache page for another request after prefill.
    caches[1].zero_()
    assert rows[0].values.count_nonzero() == len(rows[0].positions)


def test_native_handoff_rejects_padding_pages_in_live_history():
    cache = torch.zeros(2, 4, 1)
    with pytest.raises(ValueError, match="Unallocated native cache page"):
        native_cache_rows(1, (None, cache), [torch.tensor([0])], prompt_length=1)


def test_weight_bank_handoff_loads_deferred_files_and_reuses_resident_tensors(tmp_path):
    save_file = pytest.importorskip("safetensors.torch").save_file
    small = torch.arange(8, dtype=torch.int8)
    large = torch.arange(256, dtype=torch.int32)
    files = {name: tmp_path / name for name in ("small", "large")}
    save_file({"small": small}, str(files["small"]))
    save_file({"large": large}, str(files["large"]))
    uploads = []

    def upload(tensor):
        uploads.append(tensor.numel())
        return tensor.clone()

    banks = ResidentWeightBanks(files, frozenset({"large"}), torch.device("cpu"), upload)
    assert banks.load(0) == {}
    budget = files["small"].stat().st_size
    assert banks.load(budget - 1) == {}
    first = banks.load(budget)
    assert set(first) == {"small"}
    assert uploads == []
    files["small"].unlink()
    result = banks.load()
    assert result["small"] is first["small"]
    torch.testing.assert_close(result["small"], small)
    torch.testing.assert_close(result["large"], large)
    assert banks.load()["large"] is result["large"]
    assert uploads == [256]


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


@pytest.mark.skipif(not os.getenv("PYPTO_DSPARK_NZ_TEST"), reason="requires an allocated A3 NPU")
def test_native_expert_weights_and_nz_staging():
    import torch_npu  # noqa: PLC0415

    from models.deepseek_v4_flash_dspark.kernel_mode.experts import (  # noqa: PLC0415
        consume_native_expert_weights,
    )
    from models.deepseek_v4_flash_dspark.kernel_mode.weights import (  # noqa: PLC0415
        PackedNZStager,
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


@pytest.mark.skipif(
    not os.getenv("PYPTO_DSPARK_MODEL") or not os.getenv("PYPTO_DSPARK_BUNDLE"),
    reason="requires eight allocated A3 NPUs, the DSpark W8A8 checkpoint and prepared binaries",
)
def test_native_prefill_dspark_decode_matches_native_generate(tmp_path):
    prompt = tmp_path / "prompt.json"
    prompt.write_text(json.dumps(list(range(1024, 1152))))
    command = [
        sys.executable,
        "-m",
        "models.deepseek_v4_flash_dspark.kernel_mode.generate",
        "--model",
        os.environ["PYPTO_DSPARK_MODEL"],
        "--prompt",
        str(prompt),
        "--max-tokens",
        "64",
    ]
    results = []
    for name, args in (("native", ["--native"]), ("dspark", ["--bundle", os.environ["PYPTO_DSPARK_BUNDLE"]])):
        output = tmp_path / f"{name}.json"
        subprocess.run([*command, *args, "--output", str(output)], check=True)
        results.append(json.loads(output.read_text()))
    assert len(results[0]) == 64
    assert results[1] == results[0]
