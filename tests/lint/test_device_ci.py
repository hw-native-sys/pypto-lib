# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""CPU checks for CI selection and device admission."""

from contextlib import ExitStack
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / ".github/scripts"))
import run_device_tests as driver


def test_summary_from_printed_logs(tmp_path, monkeypatch, capfdbinary):
    log, summary = tmp_path / "case.log", tmp_path / "summary"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    metrics = []
    for count in (2, 4):
        log.write_bytes(b"output: \xff\n" + f"[device] inflight-cards={count} budget=4\n"
                        f"[device] queue-seconds={count}.000 replay-card-seconds=1.250\n".encode())
        driver.print_case_log(log, metrics)
        assert capfdbinary.readouterr().out == log.read_bytes()
    log.unlink()
    driver.write_summary("a5", metrics)
    report = summary.read_text()
    assert "Peak reserved cards: 4" in report
    assert "p95: 4.00 s (2 completed intervals)" in report
    assert "Replay card-seconds: 2.50" in report


def test_queue_lookup_failure_keeps_reservation(tmp_path, monkeypatch):
    def fail_lookup(command):
        raise driver.subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(driver.subprocess, "check_output", fail_lookup)
    with pytest.raises(driver.subprocess.CalledProcessError), driver.card_slots(tmp_path, 2, "request"):
        raise ConnectionError
    with pytest.raises(RuntimeError, match="Unconfirmed"), driver.card_slots(tmp_path, 1, "next"):
        pytest.fail("Reused a reservation after a failed lookup")


@pytest.mark.parametrize("counts", [(1, 1, 1, 1), (2, 1, 1), (2, 2)])
def test_a5_budget(tmp_path, monkeypatch, counts):
    def blocked(_):
        raise BlockingIOError

    monkeypatch.setattr(driver.time, "sleep", blocked)
    with ExitStack() as active:
        for i, count in enumerate(counts):
            active.enter_context(driver.card_slots(tmp_path, count, str(i)))
        with pytest.raises(BlockingIOError), driver.card_slots(tmp_path, 1, "extra"):
            pytest.fail("Exceeded the four-card budget")
    assert not list(tmp_path.glob("*.lease"))


@pytest.mark.parametrize("pending", [b"", b"task-id"])
def test_disconnected_client(tmp_path, monkeypatch, pending):
    monkeypatch.setattr(driver.subprocess, "check_output", lambda command: pending)
    with pytest.raises(ConnectionError), driver.card_slots(tmp_path, 2, "request"):
        raise ConnectionError
    if pending:
        with pytest.raises(RuntimeError, match="Unconfirmed"), driver.card_slots(tmp_path, 2, "next"):
            pytest.fail("Reused an unconfirmed reservation")
    else:
        assert not list(tmp_path.glob("*.lease"))


def test_import_closure(tmp_path, monkeypatch):
    import detect_changes as detect

    monkeypatch.chdir(tmp_path)
    package = Path("models/deepseek_v4_1_flash")
    (package / "sub").mkdir(parents=True)
    (package / "sub/helper.py").write_text("from .. import config\n")
    (package / "config.py").write_text("from .sub import helper\n")
    (package / "sub/__init__.py").touch()
    entry = package / "main.py"
    entry.write_text("from .sub.helper import value\ndef validate(): pass\n"
                     "if __name__ == '__main__': validate()\n")
    (package / "skip_draft.py").write_text(entry.read_text())
    assert detect.select_a5([str(package / "config.py")]) == [str(entry)]
    assert detect.select_a5([str(package / "sub/__init__.py")]) == [str(entry)]
    (package / "config.py").unlink()
    assert detect.select_a5([str(package / "config.py")]) == [str(entry)]
    assert detect.select_runnable([str(entry)], "a2a3") == []


@pytest.mark.parametrize(("source", "expected"), [
    ("# devices: 1", 1), ("# devices: 2", 2),
])
def test_device_count(source, expected):
    assert driver.device_count("case.py", source) == expected


@pytest.mark.parametrize("source", [
    "", "# ci: no-sim\nimport os", "# devices: 0", "# devices: 3", "# devices: 1\n# devices: 2",
    "# devices:", "# devices=2", "# ci: devices=2", "# ci: no-device",
    "import os\n# devices: 1", "  # devices: 2",
])
def test_invalid_header(source):
    with pytest.raises(ValueError):
        driver.device_count("case.py", source)


def test_entry_headers():
    import detect_changes as detect

    for path in detect._iter_source_files():
        if detect._has_main(path):
            assert driver.device_count(path, Path(path).read_text()) in (1, 2)


def test_indirect_harness_runs_on_host(tmp_path, monkeypatch):
    entry = tmp_path / "op.py"
    entry.write_text("# devices: 2\nfrom .validation import run_operator\n")
    monkeypatch.setenv("PYPTO_PROG_BUILD_DIR", str(tmp_path))

    def run(command, *, env, **kwargs):
        assert "--submit" not in command
        assert command[-2:] == ["-d", "0,1"]
        assert env["PYPTO_CI_DEVICE_COUNT"] == "2"
        return driver.subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(driver.subprocess, "run", run)
    with pytest.raises(RuntimeError, match="no device replay"):
        driver.run_case(str(entry), "a5", tmp_path / "log", tmp_path)


def test_a5_performance_starts_on_host(tmp_path):
    import ci_perf

    manifest = ci_perf.load_manifest("a5")
    for case in manifest["cases"]:
        entry = ci_perf.ROOT / case["entrypoint"]
        assert driver.device_count(entry, entry.read_text()) == case["device_count"]
        command = ci_perf.submit_command(case, tmp_path, manifest["sampling"])
        assert "task-submit" not in command
        assert "PYPTO_BENCH=1" in command


@pytest.mark.parametrize("sampling", [None, (100, 10)])
def test_replay_preserves_first_output(tmp_path, monkeypatch, sampling):
    import torch
    import ci_device as device

    monkeypatch.setattr(device.os, "environ", dict(driver.os.environ))
    request = dict(count=1, sampling=sampling, options={"device_id": 0, "platform": "a5"},
                   work_dir=str(tmp_path), windows=None, distributed=None, persistent=False,
                   reset_persistent_windows=None, readback_outputs=True,
                   args=[("out", [1], torch.float32, "stacked", None),
                         dict(name="epoch", dtype=torch.int32, value=1, compile_runtime=True, benchmark_step=2)])
    torch.save(request, tmp_path / "request.pt")
    monkeypatch.setattr(device, "normalize_config", lambda options: options)
    monkeypatch.setattr(device, "_reload_from_dir", lambda work, cfg: cfg)
    monkeypatch.setattr(device, "_validate_compiled_spec_abi",
                        lambda _, specs: setattr(specs[0], "direction", "out"))
    monkeypatch.setattr(device, "benchmark_payload", lambda stats: stats)

    def resident(cfg, specs, tensors, scalars, *args, **kwargs):
        assert cfg["device_id"] == 5
        assert scalars["epoch"].benchmark_step == 2
        tensors["out"].fill_(1)
        if kwargs["benchmark_enabled"]:
            kwargs["on_validation"]()
            tensors["out"].fill_(2)
            return {"rounds": 100}

    monkeypatch.setattr(device, "_run_l3_resident", resident)
    device.execute(tmp_path, [5])
    assert torch.load(tmp_path / "outputs.pt", weights_only=True)["out"].item() == 1
    assert (tmp_path / "benchmark.json").is_file() == bool(sampling)
