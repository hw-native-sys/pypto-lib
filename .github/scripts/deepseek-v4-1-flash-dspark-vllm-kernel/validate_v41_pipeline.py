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


def test_async_worker_publishes_only_the_completed_ids(monkeypatch):
    import importlib
    import sys
    from concurrent.futures import Future

    def output(**fields):
        return SimpleNamespace(kv_connector_output=None, **fields)

    monkeypatch.setitem(sys.modules, "v41_worker", SimpleNamespace(V41Worker=object))
    monkeypatch.setitem(sys.modules, "vllm.v1.outputs", SimpleNamespace(
        AsyncModelRunnerOutput=object, ModelRunnerOutput=output,
    ))
    monkeypatch.delitem(sys.modules, "v41_async_worker", raising=False)
    try:
        module = importlib.import_module("v41_async_worker")
        worker = module.AsyncWorker()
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
    finally:
        sys.modules.pop("v41_async_worker", None)


def test_record_once_before_first_request(monkeypatch):
    calls = []
    monkeypatch.setattr(pipeline, "rank_local_stage", lambda *args: nullcontext())
    monkeypatch.setattr(DecodeRank, "__init__", lambda self, group, worker: setattr(self, "capture", worker))
    monkeypatch.setattr(DecodeRank, "record", lambda self: calls.append("record"))
    monkeypatch.setattr(DecodeRank, "verify", lambda self: calls.append("verify"))
    monkeypatch.setattr(DecodeRank, "close", lambda self: calls.append("close"))
    pipeline.PreRecordedRank(None, True)
    with pytest.raises(ValueError, match="capture"):
        pipeline.PreRecordedRank(None, False)
    assert calls == ["verify", "record", "close"]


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
