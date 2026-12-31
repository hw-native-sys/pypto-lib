# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Host checks for the V4.1 vLLM bridge. Run with pytest in a fresh process."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from v41_kv import capture_pages, pack_rows, transfer_prompt


@pytest.fixture(scope="module", autouse=True)
def _configure_model():
    # quant imports config too. Match the worker's specialization before
    # packing any rows, independent of which test runs first.
    from prepare_v41 import specialize

    return specialize("native_w13")


def _native_rows(count, *, compressed, marker=1):
    rows = torch.full((count, 320 if compressed else 544), marker, dtype=torch.uint8)
    rows[:, 256 if compressed else 512:].view(torch.bfloat16).fill_(1)
    return rows


def test_scale_conversion_is_exact_by_default_and_requantization_is_local():
    rows = _native_rows(2, compressed=True, marker=0xC4)
    rows[0, 256:258].view(torch.bfloat16).fill_(1 / 1024)
    before = rows.clone()
    out, count = pack_rows(rows, compressed=True)
    assert count == 1 and torch.equal(rows, before)
    # E2M1 +/-2 at 1/1024 is +/-1 at the smallest nonzero E4M3 scale.
    assert out[0, 256].item() == 1 and out[0, :8].tolist() == [0xA2] * 8
    assert out[0, 8:256].tolist() == [0xC4] * 248
    assert out[1].tolist() == [0xC4] * 256 + [56] * 32


@pytest.mark.parametrize("scale", [float("inf"), float("nan"), -1.0])
@pytest.mark.parametrize("compressed", [True, False])
def test_invalid_scales_are_rejected_even_with_requantization(scale, compressed):
    rows = _native_rows(1, compressed=compressed)
    rows[:, -2:].view(torch.bfloat16).fill_(scale)
    with pytest.raises(ValueError, match="Invalid native KV"):
        pack_rows(rows, compressed=compressed, allow_requantize=True)


def test_window_zero_and_inexact_scales():
    rows = _native_rows(1, compressed=False)
    rows[:, 512:514].view(torch.bfloat16).zero_()
    with pytest.raises(ValueError, match="Zero native"):
        pack_rows(rows)
    rows[:, :32].zero_()
    packed, count = pack_rows(rows)
    assert count == 0 and packed[0, -16:].tolist() == [127] * 16
    rows[:, -2:].view(torch.bfloat16).fill_(1.5)
    with pytest.raises(ValueError, match="exact E8M0"):
        pack_rows(rows, allow_requantize=True)


def _pages(blocks):
    name = "model.layers.3.swa_cache"
    tensor = torch.arange(4 * 2).reshape(4, 2)
    config = SimpleNamespace(kv_cache_groups=[SimpleNamespace(layer_names=[name])])
    forward = SimpleNamespace(static_forward_context={name: SimpleNamespace(kv_cache=tensor)})
    worker = SimpleNamespace(model_runner=SimpleNamespace(kv_cache_config=config),
                             vllm_config=SimpleNamespace(compilation_config=forward))
    request = SimpleNamespace(block_ids=[blocks], prompt_token_ids=[7] * 129)
    return capture_pages(worker, request)


def test_physical_page_order_and_unused_tail():
    pages = _pages([3, 1, 99])
    assert pages["window", 3, 0].tolist() == [6, 7]
    assert pages["window", 3, 1].tolist() == [2, 3]
    assert len(pages) == 2


@pytest.mark.parametrize("blocks", [[0, 1], [-1, 2], [1, 1], [1, 4]])
def test_reject_invalid_live_physical_pages(blocks):
    with pytest.raises(ValueError, match="live page"):
        _pages(blocks)


@pytest.mark.parametrize("length", [64, 96, 127, 128, 129, 160, 192])
def test_transfer_only_committed_rows_and_retain_compressor_history(length):
    sources = (2, 8, 14, 20)
    layers = [
        SimpleNamespace(layer_id=i, kv_source=i if i in sources else -1,
                        mode="c2a_full" if i in sources[:3] else "other")
        for i in range(40)
    ]
    shapes = {
        "window_cache_pool": [(2, 128, 1, 528)] * 40,
        "state_cache_pool": [(2, 8, 1024)] * 3,
        **{name: [(2, r, 1, width) for r in (64, 64, 64, 128)] for name, width in
           (("compressed_cache_pool", 288), ("index_cache_pool", 64), ("index_cache_scale_pool", 4))},
    }
    plan = SimpleNamespace(source_shapes=shapes.__getitem__)
    pools = {
        name: torch.full((sum(torch.Size(s).numel() for s in dims),), 19,
                         dtype=torch.float32 if name == "state_cache_pool" else torch.uint8)
        for name, dims in shapes.items()
    }
    pools["draft_window_cache"] = torch.full((3, 2, 128, 1, 528), 19, dtype=torch.uint8)
    pages = {}
    for block in range((length + 127) // 128):
        live = min(128, length - block * 128)
        for kind, depth in (("window", 40), ("draft", 3)):
            for layer in range(depth):
                rows = _native_rows(128, compressed=False, marker=layer + 1 + block)
                rows[live:] = 255
                pages[kind, layer, block] = rows
        for layer in sources:
            n = 128 if layer == 20 else 64
            rows = _native_rows(n, compressed=True, marker=layer + block)
            rows[live * n // 128:] = 255
            pages["compressed_cache_pool", layer, block] = rows
            for kind, width in (("index_cache_pool", 64), ("index_cache_scale_pool", 4)):
                pages[kind, layer, block] = torch.full((n, width), layer + block, dtype=torch.uint8)
    for layer in sources[:3]:
        ring = torch.arange(32, dtype=torch.float32)[:, None].expand(32, 1024).contiguous()
        pages["state_cache_pool", layer, 0] = ring
    assert transfer_prompt(pages, pools, plan, layers, length) == 0
    for pool in (pools["window_cache_pool"].view(40, 256, 528), pools["draft_window_cache"].view(3, 256, 528)):
        assert pool[-1, length - 1, 0] == len(pool) + (length - 1) // 128
        assert (pool[:, length:] == 19).all()
    for name in ("index_cache_pool", "index_cache_scale_pool", "compressed_cache_pool"):
        tail = pools[name].view(-1, shapes[name][-1][-1])[-256:]
        assert tail[length - 1, 0] == 20 + (length - 1) // 128 and (tail[length:] == 19).all()
        first = pools[name].view(-1, shapes[name][0][-1])[:128]
        assert first[length // 2 - 1, 0] == 2 + (length // 2 - 1) // 64
        assert (first[length // 2:] == 19).all()
    for position in range(length - 8, length):
        assert pools["state_cache_pool"].view(3, 2, 8, -1)[0, 0, position % 8, 0] == position % 32
    del pages["draft", 2, 0]
    with pytest.raises(ValueError, match="page set"):
        transfer_prompt(pages, pools, plan, layers, length)


@pytest.mark.parametrize(
    "count,ids,valid",
    [(0, [1], False), (5, [1] * 5, False), (2, [1], False), (1, [-1], False),
     (1, [129280], False), (1, [0, -1], True), (4, [129279, 2, 3, 4], True)],
)
def test_acceptance_bounds_do_not_read_stale_tail(count, ids, valid):
    from v41_state import accepted_tokens

    if not valid:
        with pytest.raises(ValueError):
            accepted_tokens(count, ids)
    else:
        assert accepted_tokens(count, ids) == ids[:count]


@pytest.mark.parametrize("rows,limit", [(2, 1), (193, 64), (3, 0), (192, 65)])
def test_request_boundaries(rows, limit):
    from v41_state import check_request

    check_request([0, 1, 129279], 1)
    check_request([1] * 192, 64)
    check_request([1] * 128, 128)
    check_request([1] * 3, 253)
    with pytest.raises(ValueError):
        check_request([1] * 128, 129)
    with pytest.raises(ValueError):
        check_request([1] * rows, limit)


def test_owned_engram_mapping_must_remain_contiguous(monkeypatch):
    import v41_engram as engram

    payload = torch.zeros(7, 32, dtype=torch.uint8)
    addresses = [4096, 4160, 4224, 4288]
    engram._validate_mapping(payload, addresses, (7, 32), 2)
    for invalid in (addresses[:-1], [0] * 4, [4097] * 4, addresses[:2] + [4225, 4288]):
        with pytest.raises(ValueError):
            engram._validate_mapping(payload, invalid, (7, 32), 2)

    holder = SimpleNamespace(tensor=payload, ptrs=torch.tensor(addresses))
    owner = SimpleNamespace(table=holder)
    view = SimpleNamespace(device=SimpleNamespace(index=2), data_ptr=lambda: addresses[0])
    binding = engram._Binding("payload", owner, "table", holder, payload, holder.ptrs, addresses[0], view)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_device=lambda: 2), raising=False)
    binding.verify()
    owner.table = SimpleNamespace(tensor=payload, ptrs=holder.ptrs)
    with pytest.raises(RuntimeError, match="owner changed"):
        binding.verify()
    owner.table = holder
    holder.ptrs = holder.ptrs.clone()
    with pytest.raises(RuntimeError, match="owner changed"):
        binding.verify()
    holder.ptrs = binding.pointers
    binding.verify()
    payload.set_(payload.clone())
    with pytest.raises(RuntimeError, match="owner changed"):
        binding.verify()


def test_staging_claims_every_slot_once_even_with_flattened_banks():
    from v41_weights import _stage_slots

    from pypto.pypto_core import DataType

    info = {"weight": SimpleNamespace(shape=(4, 4), layout="ND", dtype=DataType.INT8)}
    counts = {"weight": 2}
    high = ("weight", 1, torch.arange(8, dtype=torch.int8).reshape(2, 4).flip(1))
    low = ("weight", 0, torch.arange(8, 16, dtype=torch.int8).reshape(4, 2).t())
    result = _stage_slots(info, counts, [high, low], "cpu")
    assert torch.equal(result["weight"], torch.cat((low[2], high[2])))
    for invalid in (
        [high], [low, high, low], [("weight", 2, high[2])], [("weight", 1, high[2][0])],
        [("weight", 0, low[2].float()), ("weight", 1, high[2].float())],
    ):
        with pytest.raises(ValueError):
            _stage_slots(info, counts, invalid, "cpu")


@pytest.mark.parametrize("rank", [0, 7])
def test_backbone_uses_the_physical_rank_and_skips_native_w13(monkeypatch, _configure_model, rank):
    from pypto.pypto_core import DataType
    from pypto_serving.model.deepseek_v41 import weight_loader
    from v41_weights import _backbone

    layout = weight_loader.DecodeWeightLayout.from_lib(_configure_model.target_fwd)
    fields = {"wqkv", "routed_w2", "routed_w1_scale", "routed_w3_scale"}
    kernel = SimpleNamespace(inputs=fields, info={
        field: SimpleNamespace(shape=(layout.slots(field), 2), dtype=DataType.UINT8, layout="ND")
        for field in fields
    })
    closed = []

    def source(path, topology, *, parallel_experts, native_moe, ep_rank):
        assert ep_rank == rank and topology.world == 8 and parallel_experts and native_moe
        try:
            for name in sorted(fields | {"routed_w1", "routed_w3"}):
                for slot in reversed(range(layout.slots(name))):
                    data = torch.tensor([[ep_rank, slot]], dtype=torch.uint8)
                    yield weight_loader.DecodeWeightSlice(name, slot, data)
        finally:
            closed.append(True)

    monkeypatch.setattr(weight_loader, "iter_decode_weight_slices", source)
    banks = _backbone(kernel, "unused", SimpleNamespace(world=8), rank, "cpu")
    assert banks.keys() == fields and closed == [True]
    for name, tensor in banks.items():
        assert tensor.tolist() == [[rank, slot] for slot in range(layout.slots(name))]
    kernel.inputs = fields | {"routed_w1"}
    with pytest.raises(ValueError, match="separately bound"):
        _backbone(kernel, "unused", SimpleNamespace(world=8), rank, "cpu")


@pytest.mark.parametrize("rank", [0, 7])
def test_reused_serving_slot_keeps_addresses_and_rejects_old_generation(tmp_path, monkeypatch, rank, _configure_model):
    import json
    from dataclasses import asdict

    import v41_state as state

    model = _configure_model
    config = dict(model_type="deepseek_v41", text_config=dict(model_type="deepseek_v41_text", **asdict(model.FLASH)))
    (tmp_path / "config.json").write_text(json.dumps(config))
    inputs = {"window_cache_pool", "state_tokens", "state_meta", "generations", "slot_ids", "accepted_ids"}
    obj = state.RequestState(tmp_path, SimpleNamespace(inputs=inputs), rank, "cpu", {})
    ptrs = obj.addresses.copy()
    pages = obj.values["window_cache_pool"]

    def transfer(_, values, plan, layers, length, **kwargs):
        assert len(layers) == 40 and len(plan.source_shapes("window_cache_pool")) == 40
        assert values["window_cache_pool"].count_nonzero() == 0
        values["window_cache_pool"][0, 0, 0, 0] = length
        return 0

    monkeypatch.setattr(state, "transfer_prompt", transfer)
    for generation, length in enumerate((192, 3), start=1):
        obj.begin(list(range(length)), 7 + generation, {}, allow_requantize=False)
        assert obj.active and obj.generation == generation and obj.addresses == ptrs
        assert obj.values["accepted_ids"].count_nonzero() == 0
        if rank == 0:
            assert pages[0, 0, 0, 0] == length
            assert obj.values["state_tokens"][0, 0] == 7 + generation
            assert obj.values["generations"][0] == generation
            assert obj.values["state_meta"][0, 6:9].tolist() == [length - 1, length - 2, length - 3]
        else:
            assert pages.count_nonzero() == 0 and (obj.values["slot_ids"] == -1).all()
        obj.values["accepted_ids"].fill_(12)
        pages[-1].fill_(21)
        with pytest.raises(RuntimeError, match="not retired"):
            obj.begin(None, None, None, allow_requantize=False)
        with pytest.raises(RuntimeError, match="stale"):
            obj.finish(generation - 1)
        obj.finish(generation)
    obj.values["window_cache_pool"] = pages.view(-1)
    with pytest.raises(RuntimeError, match="storage changed"):
        obj.verify()
    obj.values["window_cache_pool"] = pages.clone()
    with pytest.raises(RuntimeError, match="storage changed"):
        obj.verify()


@pytest.mark.parametrize("failure", ["sync", "sync+runtime", "reset", "runtime", "scratch"])
def test_close_preserves_first_error_and_can_retry(monkeypatch, failure):
    from v41_rank import DecodeRank

    rank = object.__new__(DecodeRank)
    rank.bindings = {"owner": object()}
    rank.graph, rank.runtime, rank.scratch = Mock(), Mock(), Mock()
    sync, reset, close, cleanup = Mock(), rank.graph.reset, rank.runtime.close, rank.scratch.cleanup
    monkeypatch.setattr(torch, "npu", SimpleNamespace(synchronize=sync), raising=False)
    action = dict(sync=sync, reset=reset, runtime=close, scratch=cleanup)[failure.split("+")[0]]
    action.side_effect = RuntimeError(failure)
    if failure == "sync+runtime":
        close.side_effect = RuntimeError("secondary failure")
    with pytest.raises(RuntimeError) as caught:
        rank.close()
    assert str(caught.value) == failure
    close.assert_called_once()
    cleanup.assert_called_once()
    if failure.startswith("sync"):
        reset.assert_not_called()
    assert bool(rank.bindings) == (failure != "scratch")
    action.side_effect = close.side_effect = None
    rank.close()
    rank.close()
    assert rank.runtime is rank.graph is rank.scratch is None
    assert not rank.bindings


def _check_drive_errors(rank, group):
    from smoke_v41 import _drive

    def reject(*args):
        raise ValueError("invalid request")

    engine = SimpleNamespace(add_request=reject, dp_group=group, external_launcher_dp=True)
    with pytest.raises(RuntimeError, match="rank 0.*invalid request"):
        _drive(engine, rank == 0, [1, 2, 3], None, "9", group)

    steps = [[SimpleNamespace(request_id="wrong")] if rank == 0 else [], []]
    engine.add_request = lambda *args: None
    engine.get_num_unfinished_requests = lambda: len(steps) if rank == 0 else 0

    def step():
        assert engine.should_execute_dummy_batch == (rank != 0)
        engine.should_execute_dummy_batch = False
        return steps.pop(0)

    engine.should_execute_dummy_batch = False
    engine.step = step
    with pytest.raises(RuntimeError, match="rank 0.*Unexpected DP"):
        _drive(engine, rank == 0, [1, 2, 3], None, "9", group)
    assert not steps

    # Fail the second poll on the peer. Neither rank may enter the second step.
    poll = ValueError("poll failure") if rank == 1 else True
    engine.get_num_unfinished_requests = Mock(side_effect=[True, poll, False])
    engine.step = Mock(return_value=[])
    with pytest.raises(RuntimeError, match="rank 1.*ValueError: poll failure"):
        _drive(engine, rank == 0, [1, 2, 3], None, "9", group)
    engine.step.assert_called_once_with()

    # The peer can read its local count, but neither rank may launch a third step.
    engine.get_num_unfinished_requests = Mock(side_effect=[True, True, False])
    engine.step = Mock(side_effect=[[], ValueError("step failure") if rank == 0 else []])
    with pytest.raises(RuntimeError, match="rank 0.*ValueError: step failure"):
        _drive(engine, rank == 0, [1, 2, 3], None, "9", group)
    assert engine.get_num_unfinished_requests.call_count == (2 if rank == 0 else 3)
    assert engine.step.call_count == 2

    # A simultaneous poll failure must not obscure the previous step failure.
    engine.get_num_unfinished_requests = Mock(side_effect=[True, ValueError("secondary poll")])
    engine.step = Mock(side_effect=[ValueError("first failure") if rank == 1 else []])
    with pytest.raises(RuntimeError, match="rank 1.*ValueError: first failure"):
        _drive(engine, rank == 0, [1, 2, 3], None, "9", group)
    engine.step.assert_called_once_with()


def _gloo_rank(rank, rendezvous):
    from datetime import timedelta

    import torch.distributed as dist
    from v41_rank import DecodeRank

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=30))
    try:
        _check_drive_errors(rank, dist.group.WORLD)
        bridge = object.__new__(DecodeRank)
        bridge.rank = rank
        bridge.group = dist.group.WORLD
        bridge.leader = 0
        bridge.request = SimpleNamespace(generation=8, active=True)
        bridge.limit, bridge.delivered, bridge.accepted = 4, 1, []
        bridge.delivered_ids = []
        result = torch.tensor([4, 101, 102, 103, 104] if rank == 0 else [0] * 5)
        assert bridge.receive(bridge.group, result, 8) == [101, 102, 103]
        assert bridge.delivered == 4 and bridge.accepted == [4]
        assert bridge.delivered_ids == [101, 102, 103]
        assert bridge.step() == []
        with pytest.raises(RuntimeError, match="Stale"):
            bridge.receive(bridge.group, result, 7)

        def check_owner():
            if rank == 1:
                raise ValueError("stale owner")

        bridge.verify = check_owner
        with pytest.raises(RuntimeError, match="rank 1.*stale owner"):
            bridge.launch()

        from contextlib import nullcontext

        def fail_on_peer(*args):
            if rank == 1:
                raise ValueError("injected failure")

        bridge.capture, bridge.graph = True, None
        bridge.verify = lambda: None
        bridge.runtime = SimpleNamespace(drain=lambda: None)
        bridge.kernel = SimpleNamespace(submit=fail_on_peer)
        bridge.request.values = {}
        torch.npu = SimpleNamespace(
            NPUGraph=lambda: SimpleNamespace(replay=fail_on_peer), graph=lambda g: nullcontext(),
            synchronize=lambda: None,
        )
        with pytest.raises(RuntimeError, match="rank 1.*injected failure"):
            bridge.record()
        published = torch.tensor([int(bridge.graph is not None)])
        dist.all_reduce(published)
        assert published.item() == 0, "Published a partial capture"
        bridge.kernel.submit = lambda _: None
        bridge.record()
        with pytest.raises(RuntimeError, match="rank 1.*injected failure"):
            bridge.launch()
    finally:
        dist.destroy_process_group()


def test_two_rank_publication_and_replay_failure(tmp_path):
    torch.multiprocessing.spawn(_gloo_rank, args=((tmp_path / "gloo").as_uri(),), nprocs=2, join=True)


@pytest.mark.parametrize("limit", [1, 2])
def test_generation_tracks_only_requests_with_decode(limit):
    from smoke_v41 import _check

    def result(generation):
        ids = [10, 11][:limit]
        ranks = [
            dict(rank=i, generation=generation, accepted_counts=[1] if limit > 1 else [], delivered_ids=ids[1:])
            for i in range(8)
        ]
        return dict(token_ids=ids, finish_reason="length", ranks=ranks)

    args = SimpleNamespace(native=False, max_tokens=limit, reference=None)
    first = result(limit - 1)
    _check([first, result(2 * (limit - 1))], args)
    with pytest.raises(ValueError, match="generation"):
        _check([first, result(1)], args)


def test_smoke_checks_native_ids_and_rank_agreement(tmp_path):
    import json

    from smoke_v41 import _check

    ranks = [dict(rank=i, generation=1, accepted_counts=[4, 3], delivered_ids=list(range(1, 6))) for i in range(8)]
    result = dict(token_ids=list(range(6)), prompt_token_ids=[1, 2, 3], finish_reason="length", ranks=ranks)
    args = SimpleNamespace(reference=tmp_path / "native.json", native=False, max_tokens=6, checkpoint="same")
    control = dict(worker="auto", results=[result], checkpoint="other", mode="native")
    args.reference.write_text(json.dumps(control))
    with pytest.raises(ValueError, match="checkpoint"):
        _check([result], args)
    control["checkpoint"] = args.checkpoint
    args.reference.write_text(json.dumps(control))
    _check([result], args)
    ranks[3]["accepted_counts"] = [4, 2]
    with pytest.raises(ValueError, match="rank results"):
        _check([result], args)
    ranks[3]["accepted_counts"] = [4, 3]
    for counts in ([0, 6], [1, 5], [2], [4, 1, 1]):
        for rank in ranks:
            rank["accepted_counts"] = counts
        with pytest.raises(ValueError, match="K3"):
            _check([result], args)
    for rank in ranks:
        rank["accepted_counts"] = [4, 3]
    ranks[3]["delivered_ids"][2] += 1
    with pytest.raises(ValueError, match="Rank 3 received different"):
        _check([result], args)
    ranks[3]["delivered_ids"][2] -= 1
    for rank in ranks:
        rank["delivered_ids"][-1] += 1
    result["token_ids"][-1] += 1
    with pytest.raises(ValueError, match="token 5 differs"):
        _check([result], args)


def test_checkpoint_fingerprint_uses_the_serving_shards(tmp_path):
    import json

    from smoke_v41 import _fingerprint

    (tmp_path / "config.json").write_text("{}")
    index = {"weight_map": {"weight": "shard.safetensors"}}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
    shard = tmp_path / "shard.safetensors"
    shard.write_bytes(b"x")
    expected = _fingerprint(tmp_path)
    (tmp_path / "unrelated.json").write_text("[]")
    assert expected == _fingerprint(tmp_path)
    shard.write_bytes(b"xyz")
    assert expected != _fingerprint(tmp_path)


@pytest.fixture
def scheduler_worker(monkeypatch):
    """Run the real scheduling adapter against just the vLLM V2 worker boundary."""
    import importlib
    import sys
    from types import ModuleType

    class AsyncOutput:
        def get_output(self):
            return SimpleNamespace(req_ids=["r"], sampled_token_ids=[[17]])

    class NativeWorker:
        def execute_model(self, batch):
            return self.native

        def sample_tokens(self, grammar):
            return AsyncOutput()

        def execute_dummy_batch(self):
            self.phases.append("dummy")

    outputs = ModuleType("vllm.v1.outputs")
    outputs.AsyncModelRunnerOutput = AsyncOutput
    outputs.ModelRunnerOutput = SimpleNamespace
    outputs.DraftTokenIds = lambda reqs, ids: (reqs, ids)
    outputs.EMPTY_MODEL_RUNNER_OUTPUT = object()
    modules = {
        "vllm.v1.outputs": outputs,
        "vllm.distributed": SimpleNamespace(get_dp_group=None),
        "vllm_ascend.worker.worker": SimpleNamespace(NPUWorker=NativeWorker),
    }
    for key, module in modules.items():
        monkeypatch.setitem(sys.modules, key, module)
    monkeypatch.delitem(sys.modules, "v41_worker", raising=False)
    module = importlib.import_module("v41_worker")
    try:
        worker = module.V41Worker()
        worker.phases = []
        worker._phase = worker.phases.append
        worker.fused = SimpleNamespace(
            rank=0, limit=5, request=SimpleNamespace(active=False),
            start=lambda limit: None, step=lambda: [18, 19, 20, 21], finish=lambda: "retired",
        )
        worker.fused.handoff = lambda _, req, anchor: worker.phases.append((req.req_id, anchor))
        worker.native = AsyncOutput()
        worker.start_v41(5)
        yield worker
    finally:
        sys.modules.pop("v41_worker", None)


def _batch():
    params = SimpleNamespace(max_tokens=5, temperature=0, ignore_eos=True)
    request = SimpleNamespace(req_id="r", prompt_token_ids=[5, 6, 7], sampling_params=params)
    return SimpleNamespace(
        num_scheduled_tokens={"r": 3}, scheduled_new_reqs=[request], finished_req_ids=set(),
        scheduled_spec_decode_tokens={},
    )


@pytest.mark.parametrize("delayed_native", [False, True])
@pytest.mark.parametrize("reserved", [0, 1, 3])
def test_prefill_hands_off_one_sample_and_reserves_dummy_drafts(scheduler_worker, delayed_native, reserved):
    worker = scheduler_worker
    batch = _batch()
    if delayed_native:
        worker.native = None
    assert worker.execute_model(batch) is None
    assert worker.sample_tokens(None).sampled_token_ids == [[17]]
    assert worker.take_draft_token_ids() == (["r"], [[-1, -1, -1]])
    batch.scheduled_new_reqs.clear()
    batch.num_scheduled_tokens["r"] = reserved + 1
    batch.scheduled_spec_decode_tokens["r"] = [-1] * reserved
    assert worker.execute_model(batch) is None
    with pytest.raises(RuntimeError, match="retired sampler"):
        worker.finish_v41()
    ids = worker.sample_tokens(None).sampled_token_ids[0]
    assert ids == [18, 19, 20, 21][:reserved + 1]
    while len(ids) < 4:
        worker.execute_model(batch)
        chunk = worker.sample_tokens(None).sampled_token_ids[0]
        assert 0 < len(chunk) <= reserved + 1
        ids.extend(chunk)
    assert ids == [18, 19, 20, 21]
    assert worker.phases == [1, 2, ("r", 17)] + [0] * (3 // (reserved + 1))
    assert worker.finish_v41() == "retired"
    assert not worker.active and worker.request is None


def test_rejected_owner_schedule_notifies_waiting_peers(scheduler_worker):
    batch = _batch()
    batch.num_scheduled_tokens["r"] = 2
    with pytest.raises(ValueError, match="full greedy prefill"):
        scheduler_worker.execute_model(batch)
    assert scheduler_worker.phases == [-1]


def test_idle_rank_joins_native_prefill_and_decode_in_order(scheduler_worker):
    worker = scheduler_worker
    worker.fused.rank = 1
    worker.fused.handoff = lambda _, req, anchor: worker.phases.append((req, anchor))
    worker.fused.step = lambda: worker.phases.append("decode")
    phases = iter([0, 1, 2, -1])
    worker._phase = lambda _: next(phases)
    for _ in range(3):
        worker.execute_dummy_batch()
    assert worker.phases == ["dummy", (None, None), "decode"]
    with pytest.raises(RuntimeError, match="Invalid V4.1 phase"):
        worker.execute_dummy_batch()


def test_cumulative_delivery_marks_all_tokens_in_a_step(monkeypatch):
    from contextlib import nullcontext

    import dspark_kernel
    import smoke_v41

    monkeypatch.setattr(dspark_kernel, "rank_local_stage", lambda group, name: nullcontext())

    def result(ids, reason=None):
        row = SimpleNamespace(token_ids=ids, finish_reason=reason)
        return SimpleNamespace(request_id="9", outputs=[row])

    steps = [[], [result([1])], [result([1, 2, 3])], [result([1, 2, 3, 4], "length")]]
    requests = []
    engine = SimpleNamespace(
        add_request=lambda *args: requests.append(args), get_num_unfinished_requests=lambda: len(steps),
        dp_group=None, external_launcher_dp=True,
        step=lambda: steps.pop(0),
    )
    votes = []
    monkeypatch.setattr(smoke_v41.dist, "all_reduce", lambda vote, **kw: votes.append(vote.item()))
    clock = iter([10, 11, 14, 15, 19, 20])
    monkeypatch.setattr(smoke_v41, "perf_counter", lambda: next(clock))
    assert smoke_v41._drive(engine, True, [2, 3, 4], None, "9", None) == (
        [1, 2, 3, 4], [4, 5, 5, 9], "length", 10, 10,
    )
    assert votes == [1, 1, 1, 1, 0]
    assert requests == [("9", {"prompt_token_ids": [2, 3, 4]}, None)]


def test_smoke_records_native_match_only_after_validation(tmp_path):
    import json

    from smoke_v41 import _save_report

    ranks = [dict(rank=i, generation=1, accepted_counts=[1], delivered_ids=[2]) for i in range(8)]
    result = dict(token_ids=[1, 2], prompt_token_ids=[3], finish_reason="length", ranks=ranks)
    report = dict(results=[result])
    args = SimpleNamespace(output=tmp_path / "run.json", reference=None, native=False, max_tokens=2, checkpoint="same")
    _save_report(report, args)
    assert json.loads(args.output.read_text())["native_match"] is None
    args.reference = tmp_path / "native.json"
    control = dict(worker="auto", mode="native", checkpoint="same", results=[result])
    args.reference.write_text(json.dumps(control))
    _save_report(report, args)
    assert json.loads(args.output.read_text())["native_match"] is True
    previous = args.output.read_bytes()
    result["token_ids"][0] = 9
    with pytest.raises(ValueError, match="token 0 differs"):
        _save_report(report, args)
    assert args.output.read_bytes() == previous
    args.output.unlink()
    with pytest.raises(ValueError, match="token 0 differs"):
        _save_report(report, args)
    assert not args.output.exists()


def test_smoke_rejects_overwriting_the_reference(tmp_path, monkeypatch):
    import sys

    from smoke_v41 import _arguments

    path = str(tmp_path / "native.json")
    monkeypatch.setattr(sys, "argv", [
        "smoke_v41.py", "--model", str(tmp_path), "--prompt", "unused", "--decode", str(tmp_path),
        "--sha256", "a" * 64, "--reference", path, "--output", path,
    ])
    with pytest.raises(SystemExit) as exc:
        _arguments()
    assert exc.value.code == 2


@pytest.mark.parametrize("alias", ["direct", "symlink", "hardlink"])
def test_output_cannot_replace_any_prompt(tmp_path, monkeypatch, alias):
    import sys

    from smoke_v41 import _arguments

    first, second = tmp_path / "first", tmp_path / "second"
    for path in (first, second):
        path.write_text("[1, 2, 3]")
    output = tmp_path / "out"
    if alias == "direct":
        output = second
    elif alias == "symlink":
        output.symlink_to(second)
    else:
        output.hardlink_to(second)
    monkeypatch.setattr(sys, "argv", [
        "smoke_v41.py", "--native", "--model", str(tmp_path), "--prompt", str(first),
        "--prompt", str(second), "--output", str(output),
    ])
    with pytest.raises(SystemExit) as exc:
        _arguments()
    assert exc.value.code == 2
    assert second.read_text() == "[1, 2, 3]"


@pytest.mark.parametrize("error", ["prompt", "initialization", "generation", "shutdown"])
def test_failed_rerun_preserves_success_and_first_error(tmp_path, monkeypatch, caplog, error):
    import sys

    import smoke_v41 as smoke

    output = tmp_path / "mixed.json"
    output.write_text('{"native_match":true, "results":[{}]}')
    previous = output.read_bytes()
    prompt = tmp_path / "prompt.json"
    prompt.write_text("{}" if error == "prompt" else "[1,2,3]")
    args = SimpleNamespace(
        output=output, reference=tmp_path / "ref.json", model=tmp_path, prompt=[prompt],
        max_tokens=2, repeat=1, native=True,
    )
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setattr(smoke, "_arguments", lambda: args)
    monkeypatch.setitem(sys.modules, "vllm.distributed", SimpleNamespace(get_dp_group=Mock()))
    monkeypatch.setattr(smoke.dist, "get_world_size", lambda group: 8)
    monkeypatch.setattr(smoke.dist, "get_rank", lambda group: 0)
    model = Mock()
    shutdown = model.llm_engine.engine_core.shutdown
    shutdown.side_effect = RuntimeError("shutdown")
    factory = Mock(return_value=model)
    generate = Mock()
    if error == "initialization":
        factory.side_effect = RuntimeError(error)
    if error == "generation":
        generate.side_effect = RuntimeError(error)
    monkeypatch.setattr(smoke, "_model", factory)
    monkeypatch.setattr(smoke, "_generate", generate)
    if error == "prompt":
        with pytest.raises(ValueError, match="JSON array"):
            smoke.main()
        factory.assert_not_called()
    else:
        with pytest.raises(RuntimeError, match=error):
            smoke.main()
    assert output.read_bytes() == previous
    assert shutdown.call_count == int(error in ("generation", "shutdown"))
    if error == "generation":
        assert "RuntimeError: shutdown" in caplog.text


def test_only_leader_publishes_and_failed_write_keeps_previous_report(tmp_path, monkeypatch):
    from smoke_v41 import _publish, _start_report

    output = tmp_path / "out.json"
    args = SimpleNamespace(output=output, reference=None)
    monkeypatch.setenv("RANK", "7")
    _start_report(args)
    assert not output.exists()
    monkeypatch.setenv("RANK", "0")
    _start_report(args)
    assert not output.exists()
    _publish(output, {"native_match": True, "results": [{}]})
    previous = output.read_bytes()
    def interrupt(path, data):
        path.write_bytes(data[:5].encode())
        raise OSError("interrupted")

    with monkeypatch.context() as context:
        context.setattr(type(output), "write_text", interrupt)
        with pytest.raises(OSError, match="interrupted"):
            _publish(output, {"native_match": True})
    assert output.read_bytes() == previous
    assert list(tmp_path.iterdir()) == [output]
    output.write_text('{"model_type":"deepseek_v41"}')
    with pytest.raises(ValueError, match="unrelated"):
        _start_report(args)
    assert output.read_text() == '{"model_type":"deepseek_v41"}'


def test_missing_decode_directory_preserves_previous_report(tmp_path, monkeypatch):
    import sys

    from smoke_v41 import main

    output = tmp_path / "mixed.json"
    output.write_text('{"native_match":true,"results":[{}]}')
    previous = output.read_bytes()
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setattr(sys, "argv", [
        "smoke_v41.py", "--model", str(tmp_path), "--prompt", str(tmp_path / "prompt.json"),
        "--decode", str(tmp_path / "missing"), "--sha256", "b" * 64,
        "--reference", str(tmp_path / "native.json"), "--output", str(output),
    ])
    with pytest.raises(FileNotFoundError, match="missing"):
        main()
    assert output.read_bytes() == previous


def test_inexact_compressed_group_requires_opt_in():
    rows = _native_rows(2, compressed=True, marker=0x91)
    rows[0, 256:258].view(torch.bfloat16).fill_(1 / 1024)
    before = rows.clone()
    with pytest.raises(ValueError, match="allow-requantize"):
        pack_rows(rows, compressed=True)
    out, count = pack_rows(rows, compressed=True, allow_requantize=True)
    assert count == 1 and torch.equal(rows, before)
    assert torch.equal(out[1], pack_rows(rows[1:], compressed=True)[0][0])


def test_bounded_conversion_checks_each_value_and_preserves_native_rows():
    rows = _native_rows(1, compressed=True)
    rows[0, :8] = torch.tensor([161, 129, 29, 171, 54, 150, 139, 25])
    scale = rows[0, 256:258].view(torch.bfloat16)
    scale.fill_(2**-10)
    before = rows.clone()
    out, count = pack_rows(rows, compressed=True, allow_requantize="bounded")
    assert count == 1 and torch.equal(rows, before)
    assert torch.equal(out, pack_rows(rows, compressed=True, allow_requantize=True)[0])
    with pytest.raises(ValueError, match="error bound"):
        pack_rows(rows, compressed=True)
    scale.fill_(3 * 2**-11)
    with pytest.raises(ValueError, match="error bound"):
        pack_rows(rows, compressed=True, allow_requantize="bounded")


@pytest.mark.parametrize("width", range(1, 8))
def test_native_width_in_fresh_process(width):
    import os
    import subprocess
    import sys

    env = dict(os.environ, PYPTO_V41_DSPARK_K=str(width))
    env.pop("PYPTO_V41_DECODE_SEQ", None)
    subprocess.run([sys.executable, "-B", "-c", """
import os
from prepare_v41 import specialize
from v41_state import ROWS, accepted_tokens
from pypto_serving.model.deepseek_v41.dspark_resources import DSparkResourceLayout

k = int(os.environ["PYPTO_V41_DSPARK_K"])
fused = specialize("native_w13")
assert ROWS == fused.DECODE_SEQ == k + 1
assert fused.MAX_TOKEN == 16 * ROWS
assert fused.target_fwd.MOE_TOKENS == 16 * ROWS
assert fused.draft.DRAFT_WEIGHT_BANK_SIZE == 3
layout = DSparkResourceLayout(8, 256, vocab_size=129280, draft_tokens=k)
assert layout == DSparkResourceLayout(8, 256, vocab_size=129280)
assert layout.state_shapes["state_tokens"][-1] == ROWS
assert accepted_tokens(ROWS, list(range(ROWS))) == list(range(ROWS))
try:
    accepted_tokens(ROWS + 1, list(range(ROWS + 1)))
except ValueError:
    pass
else:
    raise AssertionError("Accepted more tokens than the graph can return")
"""], env=env, check=True, timeout=120)


def test_native_width_mismatch_rejected_before_restore(tmp_path):
    import json

    from dspark_kernel import load_dspark_kernel

    request = dict(
        model="DeepseekV41ForCausalLM", ranks=8, cp_size=1, lm_head_tp_size=1, decode_batch=16,
        draft_tokens=3, engram_table_rows=[384006168, 384016682], packed_routed_weights=False,
    )
    (tmp_path / "kernel.json").write_text(json.dumps(dict(platform="a5", request=request)))
    with pytest.raises(ValueError, match="Incompatible DSpark request"):
        load_dspark_kernel(tmp_path, tmp_path, "decode", native_w13_sha256="a" * 64, draft_tokens=5)


@pytest.mark.parametrize("width", range(1, 8))
def test_scheduler_reserves_selected_width(scheduler_worker, monkeypatch, width):
    import v41_worker

    monkeypatch.setattr(v41_worker, "ROWS", width + 1)
    worker = scheduler_worker
    batch = _batch()
    worker.fused.limit = batch.scheduled_new_reqs[0].sampling_params.max_tokens = width + 2
    worker.fused.step = lambda: list(range(width + 1))
    assert worker.execute_model(batch) is None
    assert worker.sample_tokens(None).sampled_token_ids == [[17]]
    assert worker.take_draft_token_ids() == (["r"], [[-1] * width])
    batch.scheduled_new_reqs.clear()
    batch.num_scheduled_tokens["r"] = width + 1
    batch.scheduled_spec_decode_tokens["r"] = [-1] * width
    assert worker.execute_model(batch) is None
    assert worker.sample_tokens(None).sampled_token_ids == [list(range(width + 1))]
    assert worker.finish_v41() == "retired"


def test_async_context_limit_preserves_surplus_without_extra_replay(scheduler_worker):
    worker = scheduler_worker
    batch = _batch()
    req = batch.scheduled_new_reqs[0]
    req.prompt_token_ids = [5] * 192
    batch.num_scheduled_tokens["r"] = 192
    worker.fused.limit = req.sampling_params.max_tokens = 64
    worker.execute_model(batch)
    ids = worker.sample_tokens(None).sampled_token_ids[0]
    batch.scheduled_new_reqs.clear()
    counts = iter([2] + [4] * 14 + [1, 2, 1] + [1])
    tokens = iter(range(18, 81))
    worker.fused.step = lambda: [next(tokens) for _ in range(next(counts))]
    # With one pending async sample the scheduler reserves only the anchor
    # on step 17. The second accepted ID must survive until the next call.
    for step in range(1, 21):
        budget = 4 if step <= 16 else 1
        batch.num_scheduled_tokens["r"] = budget
        batch.scheduled_spec_decode_tokens["r"] = [-1] * (budget - 1)
        worker.execute_model(batch)
        chunk = worker.sample_tokens(None).sampled_token_ids[0]
        assert 0 < len(chunk) <= budget
        ids.extend(chunk)
        if len(ids) == 64:
            break
    assert ids == list(range(17, 81))
    assert worker.phases.count(2) == 19
    assert worker.phases.count(0) == 1
    assert worker.finish_v41() == "retired"


def test_partial_async_result_drains_before_next_graph(scheduler_worker):
    from concurrent.futures import Future

    worker = scheduler_worker
    result = Future()
    result.set_result((18, 19, 20, 21))
    calls = []
    worker._step = lambda: calls.append(1) or result
    assert worker._deliver(1).result() == (18,)
    assert worker._deliver(2).result() == (19, 20)
    assert worker._deliver(4).result() == (21,)
    assert calls == [1]
    assert worker._deliver(4) is result
    assert calls == [1, 1]


def test_legacy_compiler_exports_v41_entry_points():
    import inspect
    import runpy
    from pathlib import Path

    import prepare_v41

    legacy = Path(__file__).resolve().parents[1] / "deepseek-v4-flash-dspark-vllm-kernel" / "prepare_v41.py"
    exports = runpy.run_path(str(legacy))
    for name in ("specialize", "check_layout", "compile_kernel", "main"):
        assert inspect.signature(exports[name]) == inspect.signature(getattr(prepare_v41, name))
        assert Path(inspect.getfile(exports[name])).resolve() == Path(__file__).resolve().with_name("prepare_v41.py")
    with pytest.raises(ValueError, match="Unknown routed W13 layout"):
        exports["specialize"]("invalid")
