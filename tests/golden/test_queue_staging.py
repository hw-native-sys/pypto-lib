# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""CPU checks for the lifetime of Golden inputs across device queue boundaries."""

import io
import mmap
import os
import pickle
import shlex
import sys
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from golden import TensorSpec
from golden.runner import _is_sealed, _save_tensors

pytestmark = pytest.mark.skipif(not hasattr(os, "memfd_create"), reason="requires Linux memfd")


@pytest.fixture(autouse=True)
def _queue_scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / ".github/scripts"))


def test_perf_stages_only_prepared_cases_until_queue_exit(monkeypatch, tmp_path):
    import ci_perf

    cases = [
        {"case_id": "prepared", "device_count": 1, "suite": "glm5.3-flash",
         "entrypoint": "mock_glm.py", "arguments": []},
        {"case_id": "direct", "device_count": 1},
    ]
    manifest = {"platform": "a5", "cases": cases, "sampling": {"warmup": 1, "rounds": 2}}
    monkeypatch.setattr(ci_perf, "load_manifest", lambda platform=None: manifest)
    monkeypatch.setattr(ci_perf, "median_timing", lambda *args: ("Effective", 1.0))
    monkeypatch.setattr(ci_perf, "cached_native_only", nullcontext)
    monkeypatch.setattr(sys, "argv", ["ci_perf.py"])
    monkeypatch.setenv("TASK_DEVICE", "3")
    monkeypatch.setitem(sys.modules, "mock_glm", SimpleNamespace(kernel=object()))
    monkeypatch.setitem(sys.modules, "cloudpickle", pickle)
    paths = []

    def prepare(command, *, cwd, **kwargs):
        assert "prepare" in command
        metadata = {"case_id": "prepared", "function": "kernel", "runtime_dir": str(cwd)}
        ci_perf.write_json(cwd / "prepared.json", metadata)
        (cwd / "prepared-payload.pkl").write_bytes(pickle.dumps({"config": {}}))
        for subdir in ("in", "out"):
            _save_tensors(cwd / "frozen/data" / subdir, {"x": torch.ones(2)})
        return SimpleNamespace(returncode=0)

    def capture(**kwargs):
        assert Path(kwargs["golden_data"]) == paths[-1]
        assert kwargs["config"]["device_id"] == 3
        return SimpleNamespace(passed=True)

    monkeypatch.setattr(ci_perf, "make_capture", lambda *_: capture)

    class Queue:
        def __init__(self, command, **kwargs):
            self.args = shlex.split(command[-1])
            self.stdout = []
            self.returncode = 0

        def __enter__(self):
            output = Path(self.args[self.args.index("--output") + 1])
            if output.parent.name == "prepared":
                path = Path(self.args[self.args.index("--golden-data") + 1])
                paths.append(path)
                for subdir in ("in", "out"):
                    with (path / subdir / "x.pt").open("rb") as f:
                        assert _is_sealed(f)
                assert ci_perf.main(self.args[self.args.index("case"):]) == 0
            else:
                assert "--golden-data" not in self.args and "--prepared" not in self.args
            output.write_text("{}")
            return self

        def __exit__(self, *exc):
            if "--prepared" in self.args:
                assert torch.equal(torch.load(paths[-1] / "in/x.pt", weights_only=True), torch.ones(2))

    monkeypatch.setattr(ci_perf.subprocess, "run", prepare)
    monkeypatch.setattr(ci_perf.subprocess, "Popen", Queue)
    assert ci_perf.run_ci(tmp_path / "work with spaces") == 0
    assert len(paths) == 1 and not paths[0].exists()


@pytest.mark.parametrize("mode", [mmap.MAP_PRIVATE, mmap.MAP_SHARED])
def test_device_request_and_windows_are_sealed_but_output_is_writable(tmp_path, monkeypatch, mode):
    import ci_device

    @dataclass
    class Options:
        dfx: dict
        device_id: int = 0
        platform: str = "a5"

    monkeypatch.chdir(tmp_path)
    spec = TensorSpec("state", [4], torch.float32, resident=0)
    spec.direction = "inout"
    tensors = {"state": torch.ones(4)}
    window = io.BytesIO(b"window contents")
    window.seek(3)
    windows = {"k": [window]}
    monkeypatch.setitem(
        sys.modules, "pypto.runtime.window_sources", SimpleNamespace(normalize_window_sources=lambda sources: sources)
    )
    monkeypatch.setattr(ci_device, "normalize_config", lambda options: options)
    monkeypatch.setattr(ci_device, "_reload_from_dir", lambda *_: object())
    monkeypatch.setattr(
        ci_device, "_validate_compiled_spec_abi", lambda _, specs: setattr(specs[0], "direction", "inout")
    )
    submitted = []

    def dispatch(compiled, specs, buffers, *args, window_sources, **kwargs):
        assert window_sources["k"][0].read() == b"window contents"
        buffers["state"].add_(2)

    def submit(command, *, check):
        path = Path(command[-1])
        submitted.append(path)
        for name in ("request.pt", "window-0-0"):
            with (path / name).open("rb") as f:
                assert _is_sealed(f)
        ci_device.execute(path, [0])
        initial = torch.load(path / "request.pt", weights_only=True)["args"][0][-1]
        assert torch.equal(initial, torch.ones(4))
        assert (path / "outputs.pt").is_file()

    monkeypatch.setattr(ci_device, "_run_l3_resident", dispatch)
    monkeypatch.setattr(ci_device.subprocess, "run", submit)
    with torch.serialization.set_default_mmap_options(mode):
        ci_device.submit_dispatch(
            1, lambda: None, None, SimpleNamespace(output_dir=tmp_path), [spec], tensors, {},
            SimpleNamespace(run_options=lambda: Options({})), readback_outputs=True,
            window_sources=windows, persistent=False, reset_persistent_windows=None,
        )
    assert window.tell() == 3 and torch.equal(tensors["state"], torch.full((4,), 3.0))
    assert len(submitted) == 1 and not submitted[0].exists()
