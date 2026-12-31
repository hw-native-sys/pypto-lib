# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Exercise asynchronous delivery with CPU events and a separate Gloo group."""

import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import v41_pipeline as pipeline
from v41_rank import DecodeRank
from v41_state import ROWS


class _Event:
    def __init__(self):
        self.ready = threading.Event()
        self.waiting = threading.Event()
        self.failure = None

    def record(self, stream):
        self.waiting.clear()

    def synchronize(self):
        self.waiting.set()
        if not self.ready.wait(timeout=10):
            raise TimeoutError("Result thread did not receive a device completion")
        if self.failure:
            raise self.failure


def _rank(rank, group, results):
    bridge = object.__new__(pipeline.AsyncRank)
    bridge.rank, bridge.leader = rank, 0
    bridge.group, bridge.results = group, results
    bridge.device = SimpleNamespace(index=rank)
    bridge.delivery = pipeline.AsyncResults(
        bridge.device, results, pipeline.rank_local_stage, lambda: torch.empty(ROWS + 1, dtype=torch.int32),
    )
    bridge.accepted, bridge.delivered, bridge.limit = [], 1, 1 + 2 * ROWS
    bridge.delivered_ids = []
    bridge.launch = lambda: None
    bridge.graph = None
    bridge.runtime = None
    bridge.bindings = {}
    bridge.scratch = None
    bridge.request = SimpleNamespace(
        active=True, generation=2, reencoded=0,
        values={
            "accepted_counts": torch.tensor([ROWS]),
            "accepted_ids": torch.arange(1, ROWS + 1, dtype=torch.int32).unsqueeze(0),
        },
    )

    def retire(generation):
        assert generation == bridge.request.generation
        bridge.request.active = False

    bridge.request.finish = retire
    return bridge


@pytest.fixture
def local_rank(monkeypatch):
    monkeypatch.setattr(pipeline, "rank_local_stage", lambda *args: nullcontext())
    monkeypatch.setattr(dist, "broadcast", lambda *args, **kwargs: None)
    npu = _fake_npu(0)
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    bridge = _rank(0, None, None)
    try:
        yield bridge
    finally:
        for event in bridge.delivery.events:
            event.ready.set()
        if bridge.delivery.executor is not None:
            bridge.delivery.executor.shutdown(wait=True)


def test_one_outstanding_step_and_clipped_tail(local_rank):
    rank = local_rank
    rank.limit = 1 + ROWS + 1  # Native sample, one full step, then a clipped token.
    launched = []
    rank.launch = lambda: launched.append(rank.delivery.index)
    first = rank.step()
    assert rank.delivery.events[0].waiting.wait(timeout=10)
    assert not first.done() and rank.delivered == 1
    rank.request.values["accepted_ids"].fill_(10)
    with ThreadPoolExecutor(max_workers=1) as scheduler:
        second_submit = scheduler.submit(rank.step)
        try:
            assert not second_submit.done() and launched == [0]
        finally:
            rank.delivery.events[0].ready.set()
        second = second_submit.result(timeout=10)
    assert first.result() == tuple(range(1, ROWS + 1))
    assert rank.delivery.events[1].waiting.wait(timeout=10)
    rank.delivery.events[1].ready.set()
    assert second.result(timeout=10) == (10,)
    assert rank.step().result() == ()
    assert launched == [0, 1]
    receipt = rank.finish()
    assert receipt["accepted_counts"] == [ROWS, ROWS]
    assert receipt["delivered_ids"] == [*range(1, ROWS + 1), 10]
    assert not rank.request.active


def test_finish_drains_before_reusing_slot(local_rank):
    rank = local_rank
    rank.request.values["accepted_counts"].fill_(ROWS - 1)
    rank.request.values["accepted_ids"][0, -1] = -1  # Rejected draft must not reach the caller.
    future = rank.step()
    assert rank.delivery.events[0].waiting.wait(timeout=10)
    with ThreadPoolExecutor(max_workers=1) as caller:
        retirement = caller.submit(rank.finish)
        try:
            assert rank.request.active and not retirement.done()
        finally:
            rank.delivery.events[0].ready.set()
        assert retirement.result(timeout=10)["generation"] == 2
    assert future.result() == tuple(range(1, ROWS))
    rank.start(1)
    assert rank.step().result() == () and rank.delivery.index == 1
    receipt = rank.finish()
    assert receipt["accepted_counts"] == receipt["delivered_ids"] == []


def test_result_cannot_escape_its_generation(local_rank):
    rank = local_rank
    future = rank.step()
    assert rank.delivery.events[0].waiting.wait(timeout=10)
    rank.request.generation += 1
    rank.delivery.events[0].ready.set()
    with pytest.raises(RuntimeError, match="Stale"):
        future.result(timeout=10)
    assert rank.delivered == 1 and not rank.accepted
    with pytest.raises(RuntimeError, match="Stale"):
        rank.close()
    assert rank.delivery.executor is None and rank.request is None


def test_result_thread_rejects_wrong_device(local_rank, monkeypatch):
    monkeypatch.setattr(torch.npu, "current_device", lambda: 1)
    with pytest.raises(RuntimeError, match="Wrong device"):
        local_rank.step().result(timeout=10)
    assert local_rank.delivered == 1


@pytest.fixture
def workers(monkeypatch):
    import importlib
    import sys

    class NativeWorker:
        def compile_or_warm_up_model(self):
            return "native ready"

    def output(**fields):
        return SimpleNamespace(kv_connector_output=None, **fields)

    monkeypatch.setitem(sys.modules, "vllm_ascend.worker.worker", SimpleNamespace(NPUWorker=NativeWorker))
    monkeypatch.setitem(sys.modules, "vllm.distributed", SimpleNamespace(
        get_dp_group=lambda: SimpleNamespace(cpu_group=None),
    ))
    monkeypatch.setitem(sys.modules, "vllm.v1.outputs", SimpleNamespace(
        AsyncModelRunnerOutput=object, ModelRunnerOutput=output, DraftTokenIds=object, EMPTY_MODEL_RUNNER_OUTPUT=None,
    ))
    for name in ("v41_worker", "v41_async_worker"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    try:
        yield importlib.import_module("v41_async_worker")
    finally:
        for name in ("v41_worker", "v41_async_worker"):
            sys.modules.pop(name, None)


def test_async_worker_publishes_only_the_completed_ids(workers):
    from concurrent.futures import Future

    worker = workers.AsyncWorker()
    worker.request_id = "first"
    future = Future()
    envelope = worker._output(future)
    worker.request_id = "next"
    assert envelope.get_kv_connector_output() is None and not future.done()
    future.set_result((91, 87))
    result = envelope.get_output()
    assert result.req_ids == ["first"] and result.sampled_token_ids == [[91, 87]]
    failed = Future()
    failed.set_exception(RuntimeError("completion failed"))
    with pytest.raises(RuntimeError, match="completion failed"):
        worker._output(failed).get_output()


@pytest.mark.parametrize("worker_name,eager,override,early", [
    ("V41Worker", False, None, False),
    ("V41Worker", False, True, True),
    ("PreRecordedWorker", False, None, True),
    ("AsyncWorker", False, None, True),
    ("AsyncWorker", False, False, False),
    ("V41Worker", True, None, False),
    ("AsyncWorker", True, None, False),
])
def test_recording_and_delivery_are_independent(workers, monkeypatch, worker_name, eager, override, early):
    import sys

    import smoke_v41
    import v41_rank

    argv = ["smoke", "--model", ".", "--prompt", "p", "--decode", ".", "--sha256", "a" * 64, "--output", "out"]
    if worker_name != "V41Worker":
        argv += ["--worker-class", "v41_async_worker." + worker_name]
    if override is not None:
        argv.append("--pre-record" if override else "--no-pre-record")
    if eager:
        argv.append("--eager")
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=lambda **kwargs: SimpleNamespace(**kwargs)))
    config = smoke_v41._model(smoke_v41._arguments())
    assert config.worker_cls.rsplit(".", 1)[1] == worker_name
    calls = []
    graph = SimpleNamespace(replay=lambda: calls.append("replay"))
    npu = _fake_npu(0)
    npu.empty_cache = npu.synchronize = lambda: None
    npu.NPUGraph = lambda: graph
    npu.graph = lambda g: nullcontext()
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    monkeypatch.setattr(v41_rank, "rank_local_stage", lambda *args: nullcontext())
    monkeypatch.setattr(pipeline, "rank_local_stage", lambda *args: nullcontext())
    monkeypatch.setattr(pipeline, "result_group", lambda group: None)
    monkeypatch.setattr(dist, "broadcast", lambda *args, **kwargs: None)
    monkeypatch.setattr(pipeline.AsyncRank, "_slot", lambda self: torch.empty(ROWS + 1, dtype=torch.int32))

    def init(rank, group, worker):
        rank.group, rank.device, rank.capture = group, SimpleNamespace(index=0), not eager
        rank.graph, rank.limit = None, None
        rank.runtime = SimpleNamespace(drain=lambda: calls.append("drain"))
        rank.kernel = SimpleNamespace(submit=lambda values: calls.append("submit"))
        rank.rank = rank.leader = 0
        rank.request = SimpleNamespace(active=False, generation=1, values={
            "accepted_counts": torch.tensor([1]),
            "accepted_ids": torch.arange(1, ROWS + 1, dtype=torch.int32).unsqueeze(0),
        })
        rank.verify = lambda: calls.append("verify")

    monkeypatch.setattr(DecodeRank, "__init__", init)
    monkeypatch.setattr(DecodeRank, "close", lambda self: None)
    original_init = pipeline.AsyncRank.__init__

    def checked_init(*args):
        original_init(*args)
        assert not calls

    monkeypatch.setattr(pipeline.AsyncRank, "__init__", checked_init)
    worker = getattr(workers, worker_name)()
    worker.vllm_config = config
    assert worker.compile_or_warm_up_model() == "native ready"
    rank = worker.fused
    try:
        assert isinstance(rank, pipeline.AsyncRank) == (worker_name == "AsyncWorker")
        assert calls == (["verify", "drain", "submit"] if early else [])
        rank.start(3)
        rank.request.active = True
        for i in range(2):
            rank.request.values["accepted_ids"][0, 0] = 71 + i
            result = rank.step()
            if worker_name == "AsyncWorker":
                assert not result.done()
                rank.delivery.events[i].ready.set()
                result = result.result(timeout=10)
            assert list(result) == [71 + i]
        assert rank.delivered_ids == [71, 72]
        assert calls.count("submit") == (2 if eager else 1)
        assert calls.count("replay") == (0 if eager else 2)
        assert (rank.graph is None) == eager
    finally:
        rank.close()


def test_prepare_error_releases_unpublished_worker(workers, monkeypatch):
    calls = []
    npu = _fake_npu(0)
    npu.empty_cache = lambda: None
    monkeypatch.setattr(torch, "npu", npu, raising=False)

    def fail():
        raise RuntimeError("record failed")

    worker = workers.PreRecordedWorker()
    worker.vllm_config = SimpleNamespace(additional_config={})
    worker.rank_type = lambda *args: SimpleNamespace(
        capture=True, prepare_graph=fail, close=lambda: calls.append("close"),
    )
    with pytest.raises(RuntimeError, match="record failed"):
        worker.compile_or_warm_up_model()
    assert calls == ["close"] and not hasattr(worker, "fused")


@pytest.mark.parametrize("mode", [["--native"], ["--decode", ".", "--sha256", "a" * 64, "--eager"]])
def test_reject_recording_without_capture(monkeypatch, mode):
    import sys

    from smoke_v41 import _arguments

    monkeypatch.setattr(sys, "argv", ["smoke", "--model", ".", "--prompt", "p", "--output", "out",
                                      *mode, "--pre-record"])
    with pytest.raises(SystemExit) as exc:
        _arguments()
    assert exc.value.code == 2


def _distributed(rank, rendezvous):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=30))
    group = dist.group.WORLD
    results = pipeline.result_group(group)
    torch.npu = _fake_npu(rank)
    bridge = _rank(rank, group, results)
    try:
        future = bridge.step()
        assert bridge.delivery.events[0].waiting.wait(timeout=10)
        # An unrelated scheduler collective must complete while both threads wait.
        phase = torch.tensor([23 if rank == 0 else -1])
        dist.broadcast(phase, src=0, group=group)
        assert phase.item() == 23 and not future.done()
        bridge.delivery.events[0].ready.set()
        assert future.result(timeout=10) == tuple(range(1, ROWS + 1))
        if rank == 1:
            bridge.delivery.events[1].failure = RuntimeError("event failed")
        future = bridge.step()
        bridge.delivery.events[1].ready.set()
        with pytest.raises(RuntimeError, match="rank 1.*event failed"):
            future.result(timeout=10)
        assert bridge.delivered == 1 + ROWS and bridge.accepted == [ROWS]
    finally:
        for event in bridge.delivery.events:
            event.ready.set()
        bridge.delivery.executor.shutdown(wait=True)
        dist.destroy_process_group(results)
        dist.destroy_process_group(group)


def test_result_group_is_separate_and_propagates_failures(tmp_path):
    torch.multiprocessing.spawn(_distributed, args=((tmp_path / "pipeline").as_uri(),), nprocs=2, join=True)


def test_timing_requires_identical_work_and_counts_all_intervals():
    from copy import deepcopy

    from compare_v41 import compare

    ranks = [dict(rank=i, generation=1, accepted_counts=[2, 1], delivered_ids=[1, 2, 3]) for i in range(8)]
    item = dict(
        token_ids=[0, 1, 2, 3], prompt_token_ids=[4, 5, 6], ranks=ranks, finish_reason="length",
        start_seconds=3, elapsed_seconds=9, arrival_seconds=[2, 4, 4, 8],
    )
    before = dict(
        mode="capture", sha256="a" * 64, versions={}, kv_bytes=1024, allow_requantize=False, results=[item],
        worker="sync", native_match=True, init_seconds=3, checkpoint="c" * 64, draft_tokens=ROWS - 1,
    )
    after = deepcopy(before)
    after["worker"] = "async"
    report = compare([before, after])
    eager = dict(before, mode="eager")
    assert compare([eager, dict(after, mode="eager")])[1]["mode"] == "eager"
    with pytest.raises(ValueError, match="decode mode"):
        compare([eager, after])
    with pytest.raises(ValueError, match="pre-record"):
        compare([eager, dict(eager, pre_record_override=True)])
    assert report[0]["requests"][0] == {
        "ttft_ms": 2000, "first_to_second_ms": 2000, "after_second_ms_per_token": 2000,
        "request_ms": 9000, "start_to_last_ms": 11000,
    }
    legacy = after.copy()
    del legacy["draft_tokens"]
    if ROWS == 4:
        assert compare([before, legacy]) == report
    else:
        with pytest.raises(ValueError, match="DSpark width"):
            compare([before, legacy])
    with pytest.raises(ValueError, match="DSpark width"):
        compare([before, dict(after, draft_tokens=5 if ROWS == 4 else 3)])
    bounded = dict(after, kv_conversion="bounded")
    for control in (before, dict(before, kv_conversion="0")):
        with pytest.raises(ValueError, match="KV conversion"):
            compare([control, bounded])
    assert compare([dict(before, kv_conversion="bounded"), bounded]) == report
    invalid = dict(after, checkpoint="d" * 64)
    with pytest.raises(ValueError, match="checkpoint"):
        compare([before, invalid])
    for where, key, value in (
        ("run", "init_seconds", float("nan")), ("request", "start_seconds", 2),
        ("request", "elapsed_seconds", float("inf")), ("request", "arrival_seconds", [1, 4, 3, 9]),
    ):
        invalid = deepcopy(after)
        target = invalid if where == "run" else invalid["results"][0]
        target[key] = value
        with pytest.raises(ValueError, match="times"):
            compare([before, invalid])
    for rank in after["results"][0]["ranks"]:
        rank["accepted_counts"] = [1, 2]
    with pytest.raises(ValueError, match="ranks"):
        compare([before, after])
    after["sha256"] = "b" * 64
    with pytest.raises(ValueError, match="sha256"):
        compare([before, after])


@pytest.mark.parametrize("matched", [False, None, 1, "missing"])
def test_compare_rejects_unverified_results(matched):
    from compare_v41 import compare

    run = dict(mode="capture", sha256="a" * 64, versions={}, kv_bytes=1024, allow_requantize=False,
               results=[dict(token_ids=[1])], worker="sync", init_seconds=0, checkpoint="c" * 64)
    if matched != "missing":
        run["native_match"] = matched
    with pytest.raises(ValueError, match="native reference"):
        compare([run, run])


def _fake_npu(rank):
    return SimpleNamespace(
        Event=_Event, set_device=lambda device: None, current_device=lambda: rank, current_stream=lambda: 0,
    )


def test_reuse_with_structured_payload(monkeypatch):
    from vllm_async_results import AsyncResults

    monkeypatch.setattr(torch, "npu", _fake_npu(0), raising=False)
    channel = object()
    buffers = []

    def allocate():
        slot = {"scores": torch.zeros(2, 3), "lengths": torch.zeros(2, dtype=torch.int64)}
        buffers.append(slot)
        return slot

    def deliver(group, slot):
        assert group is channel
        return slot["scores"].tolist(), slot["lengths"].tolist()

    pipe = AsyncResults(SimpleNamespace(index=0), channel, lambda *args: nullcontext(), allocate)
    outputs = []
    try:
        for i in range(3):
            def copy(slot, value=i):
                assert slot is buffers[value % 2]
                slot["scores"].fill_(value)
                slot["lengths"].copy_(torch.tensor([value, value + 1]))

            future = pipe.submit(copy, lambda: None, deliver)
            pipe.events[i % 2].ready.set()
            with pytest.raises(RuntimeError, match="drained"):
                pipe.submit(copy, lambda: None, deliver)
            pipe.drain()
            outputs.append(future.result())
    finally:
        pipe.close()
    assert outputs == [([[i] * 3] * 2, [i, i + 1]) for i in range(3)]
    with pytest.raises(RuntimeError, match="open"):
        pipe.submit(copy, lambda: None, deliver)
