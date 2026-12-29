# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Measure one real TP8 request at 16K and 128K, with optional 256K performance replay."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from datetime import datetime
import hashlib
import inspect
from itertools import product
import json
import math
import os
from pathlib import Path
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "scripts.v41_lowlat_eval"

from scripts.v41_dataset import dataset
from scripts.v41_dspark_eval import versions

from . import program
from .metrics import summarize
from .report import write_report
from .scenario import CONTEXTS, PLAN, RESULT, SUPPORTED_CONTEXTS, TP, check_scenario, scenario_fields


def _integers(value):
    numbers = tuple(map(int, value.split(",")))
    if not numbers or min(numbers) < 0 or len(set(numbers)) != len(numbers):
        raise argparse.ArgumentTypeError("Expected distinct nonnegative integers")
    return numbers


def _dataset_directory(value):
    directory = dataset.default_directory() if value is None else Path(value)
    if not directory.is_absolute():
        raise ValueError("Use an absolute path to the released prompt bank")
    return directory


def parser():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = cli.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--workdir", type=Path, default=Path("build_output/v41_lowlat_eval"))
    common.set_defaults(lowlat=True)
    versions.add_mode_arg(common)
    commands.add_parser("sync", parents=[common], help="Resolve the source lock and prepare checkouts")

    common.add_argument("--dataset-dir", type=_dataset_directory, default=dataset.default_directory(),
                        help="Absolute copy of the locked natural prompts (default: shared release)")
    common.add_argument("--warmup", type=int, help="Warmup steps, default 10")
    common.add_argument("--rounds", type=int, help="Measured steps, default 100")
    prep = commands.add_parser("prepare", parents=[common], help="Convert inputs and prebuild on CPU")
    prep.add_argument("--tp", type=int, choices=(TP,), default=TP)
    prep.add_argument("--contexts", type=_integers, help="16K, 128K and/or 256K in tokens (default 16384,131072)")
    prep.add_argument("--engram-storage", choices=("host", "device"), default="device", help="Full Engram placement")
    prep.add_argument("--weights-dir", type=Path, default=os.getenv("V41_LOWLAT_WEIGHTS"), help="Offline TP8 pack")
    prep.add_argument("--routed-layout", choices=("nz", "native"), help="Default nz in latest, native in fixed")
    prep.add_argument("--checkpoint", type=Path, help="Original checkpoint including both full Engram banks")
    prep.add_argument("--snapshot-dir", action="append", type=Path, help="Confirm the locked KV path per context")
    prep.add_argument("--rank", type=_integers, help="Source ranks, replayed separately. Default 0")
    prep.add_argument("--request", type=int, default=0, choices=(0,), help="One prompt per source rank")
    prep.add_argument("--warm-cache", action="store_true", help="Read weight files before device allocation")
    prep.add_argument("--with-accuracy", action="store_true", help="Also prebuild the natural-accept A5 program for accuracy")
    commands.add_parser("prepare-accuracy", parents=[common], help="Prebuild the natural-accept A5 program on CPU for an existing plan")
    acc = commands.add_parser("accuracy", parents=[common], allow_abbrev=False,
                              help="Run non-timed greedy natural-accept decode and save decoded text")
    acc.add_argument("-d", "--device", type=_integers, default=os.environ.get("TASK_DEVICE"))
    acc.add_argument("--cases", type=_integers, help="Run only these zero-based prepared case indices")
    acc.add_argument("--min-tokens", type=int, default=64, help="Minimum accepted tokens to generate unless EOS arrives first")
    acc.add_argument("--output-dir", type=Path, help="New result directory")
    acc.add_argument("--log-file", type=Path, help=argparse.SUPPRESS)
    acc.add_argument("--lang", choices=("zh", "en"), default="zh")
    for name in ("run", "perf"):
        run = commands.add_parser(name, parents=[common], allow_abbrev=False,
                                  help="Measure real TP8 decode with fixed acceptance (performance only)")
        run.add_argument("-d", "--device", type=_integers, default=os.environ.get("TASK_DEVICE"))
        replay = run.add_mutually_exclusive_group()
        replay.add_argument("--check-replay", action="store_true", help="Restore each request and verify a second decode")
        if name == "perf":
            replay.add_argument(
                "--two-inflight", action="store_true",
                help="Overlap two TP8 steps only if peers finish resetting counters before the next notifications",
            )
        else:
            run.set_defaults(two_inflight=False)
        run.add_argument("--cases", type=_integers, help="Run only these zero-based prepared case indices")
        run.add_argument("--output-dir", type=Path, help="New result directory")
        run.add_argument("--log-file", type=Path, help=argparse.SUPPRESS)
        run.add_argument("--lang", choices=("zh", "en"), default="zh")
        run.add_argument("--temperature", type=float)
        run.add_argument("--seed", type=int)
    report = commands.add_parser("report", help="Regenerate reports from raw result JSON without an NPU")
    report.add_argument("results", type=Path, nargs="+", help="Results directories or results.json files")
    report.add_argument("--output-dir", type=Path, required=True)
    report.add_argument("--archive", action="store_true", help="Read pre-dataset results separately, offline only")
    report.add_argument("--lang", choices=("zh", "en"), default="zh")
    return cli


def _sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _configure(args):
    records = versions.configure_versions(args, {})
    pins = versions.pinned_sources(*versions.DEFAULT_PINS)
    program.SIMPLER_COMMIT = pins["simpler"]
    source = Path(records["pypto_lib"]["path"])
    mode = versions.version_mode(args, {})
    program.ROOT = source
    if mode == "latest":
        from .model_overlay import prepare_model, verify_model

        target = versions.sources_dir(args.workdir) / "lowlat" / pins["pypto_lib"]
        select = prepare_model if args.command in ("prepare", "sync") else verify_model
        program.ROOT = select(source, target)
    os.environ["V41_LOWLAT_LIB_ROOT"] = str(program.ROOT)
    return {"pins": pins, "version_mode": mode, "model_revision": pins["pypto_lib"]}


def _write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def _sizes(args, defaults):
    warmup = args.warmup if args.warmup is not None else defaults["warmup"]
    rounds = args.rounds if args.rounds is not None else defaults["rounds"]
    if warmup < 1 or rounds <= 0:
        raise ValueError("Use at least one warmup for the initial anchor and positive rounds")
    return warmup, rounds


def _custom_256k_snapshot(path: Path, identity: str) -> Path:
    """Validate an explicit full Serving snapshot for performance replay."""
    raw_path = Path(path).expanduser()
    if not raw_path.is_absolute() or raw_path.is_symlink():
        raise ValueError("256K --snapshot-dir must be an absolute regular directory")
    path = raw_path.resolve()
    if not path.is_dir():
        raise ValueError("256K --snapshot-dir must be an absolute regular directory")
    try:
        manifest = json.loads((path / "manifest.json").read_bytes())
        config = manifest["dump_config"]
        geometry = manifest["pool_geometry"]
    except (FileNotFoundError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError("Invalid 256K Serving snapshot manifest") from exc
    if not isinstance(manifest, dict) or not isinstance(config, dict) or not isinstance(geometry, dict):
        raise ValueError("Invalid 256K Serving snapshot manifest")
    if (manifest.get("format") != "v41_dspark_snapshot_v1" or manifest.get("world_size") != TP
            or geometry.get("prompt_tokens") != 262144 or geometry.get("requests_per_rank") != 1
            or config.get("checkpoint_identity") != identity):
        raise ValueError("256K snapshot is not a TP8 capture for the selected checkpoint")
    return path


def _snapshot_prompt_tokens(path: Path) -> int | None:
    try:
        manifest = json.loads((Path(path) / "manifest.json").read_bytes())
        return int(manifest["pool_geometry"]["prompt_tokens"])
    except (FileNotFoundError, KeyError, TypeError, ValueError, json.JSONDecodeError):
        return None


def _snapshots(args, work, identity):
    """Use locked captures for 16K/128K and an explicit full snapshot for 256K performance."""
    from scripts.v41_dspark_eval.dataset_kv import verified_snapshot

    contexts = args.contexts or CONTEXTS
    if not set(contexts) <= set(SUPPORTED_CONTEXTS):
        raise ValueError("Use 16384, 131072 and/or 262144 for --contexts")
    directory = _dataset_directory(args.dataset_dir)
    explicit = tuple(Path(path).expanduser() for path in (args.snapshot_dir or ()))
    explicit_resolved = tuple(path.resolve() for path in explicit)
    if explicit and len(explicit) != len(contexts):
        raise ValueError("Provide one --snapshot-dir per selected context")
    selected = []
    for length in contexts:
        if length == 262144:
            if not explicit:
                raise ValueError("256K performance requires an explicit full Serving --snapshot-dir")
            candidates = [path for path in explicit if _snapshot_prompt_tokens(path) == length]
            if len(candidates) != 1:
                raise ValueError("Expected exactly one explicit 256K Serving snapshot")
            selected.append(_custom_256k_snapshot(candidates[0], identity))
            continue
        expected = verified_snapshot(directory, identity, length)[0]
        if explicit and expected not in explicit_resolved:
            raise ValueError("Explicit 16K/128K snapshots must match the locked paths")
        selected.append(expected)
    return selected


def _prepare(args):
    warmup, rounds = _sizes(args, {"warmup": 10, "rounds": 100})
    steps = warmup + rounds
    selected = _configure(args)
    mode, storage = "real", args.engram_storage
    program.check_simpler()
    layout = program.routed_layout(selected["version_mode"], args.routed_layout)
    model = program.load_entry(args.tp, mode, storage, layout=layout)
    accept = program.replay_accept(model)
    key = program.build_key(args.tp, mode, storage, layout=layout, fixed_accept=accept)
    work = args.workdir.resolve()
    work.mkdir(parents=True, exist_ok=True)
    plan = {
        "format": PLAN, "routed_layout": layout, **scenario_fields(accept), "engram_storage": storage,
        "simpler_commit": program.SIMPLER_COMMIT,
        "warmup": warmup, "rounds": rounds, "build_id": key, **selected, "cases": [],
    }
    import torch
    from scripts.v41_dspark_eval.data_io import checkpoint_identity, default_model_dir, warm_page_cache
    from .snapshot import prepare_snapshot
    from .weights import WeightPack

    checkpoint = (args.checkpoint or default_model_dir()).resolve()
    if args.weights_dir is None:
        suffix = "-lowlat-tp8-nz" if layout == "nz" else "-lowlat-tp8"
        args.weights_dir = checkpoint.parent.parent / "shared" / (checkpoint.name + suffix)
    if not (args.weights_dir / "manifest.json").is_file():
        raise FileNotFoundError("Provide a real TP8 pack with --weights-dir or V41_LOWLAT_WEIGHTS")
    identity = checkpoint_identity(checkpoint)
    cfg = json.loads((checkpoint / "config.json").read_text())
    plan.update(checkpoint=str(checkpoint), weights_dir=str(args.weights_dir.resolve()),
                checkpoint_identity=identity, eos=cfg.get("eos_token_id", cfg.get("text_config", {}).get("eos_token_id")))
    pack = WeightPack(args.weights_dir, checkpoint, model.build_tensor_specs(), layout=layout)
    plan["weight_id"] = pack.identity
    plan["pack_checkpoint_bound"] = pack.checkpoint_bound
    plan["converter"] = _sha(Path(__file__).with_name("snapshot.py"))
    plan["dataset_id"] = dataset.default_directory().name
    if not pack.checkpoint_bound:
        print("Legacy v1 pack records a checkpoint path only. Use pack --verify-only to check source samples.")
    for directory, rank in product(_snapshots(args, work, identity), args.rank or (0,)):
        config = json.loads((directory / "manifest.json").read_bytes())["dump_config"]
        case = prepare_snapshot(directory, rank=rank, request=args.request, steps=steps)
        metadata = case["metadata"]
        metadata.update(dataset_id=config["dataset_id"], prompt_sha256=config["prompt_sha256"],
                        capture_pins=config["capture_pins"], serving_build=config["serving_build"])
        if metadata["prompt_tokens"] == 262144:
            metadata["snapshot_validation"] = "custom_256k_performance"
        else:
            dataset.check_capture(metadata, metadata["prompt_tokens"], producer=True)
        if metadata["checkpoint_identity"] != identity:
            raise ValueError("Snapshot and lowlat weights refer to different checkpoints")
        if any((metadata["snapshot_id"], rank) == (saved["snapshot_id"], saved["rank"]) for saved in plan["cases"]):
            raise ValueError("Duplicate source snapshot")
        inputs = work / "inputs"
        inputs.mkdir(exist_ok=True)
        temporary = inputs / "case.tmp"
        torch.save(case, temporary)
        sha = _sha(temporary)
        temporary.replace(inputs / f"{sha}.pt")
        plan["cases"].append({**metadata, "input_sha256": sha})
        print(f"Converted {metadata['prompt_tokens']} tokens at anchor {metadata['anchor']} "
              f"with {len(case['reference_tokens'])} reference IDs", flush=True)
    if args.warm_cache:
        warm_page_cache(pack.files, label="lowlat TP8")
    compiled_dir = program.compile_model(work, model, key, args.tp)
    for i, case in enumerate(plan["cases"]):
        specs = model.build_tensor_specs(start_pos=case["anchor"], decode_steps=steps)
        if i == 0:
            compiled = program.open_program(compiled_dir, program.run_config(range(args.tp)), key, specs, storage)
        else:
            program.validate_abi(compiled, specs, storage)
    if args.with_accuracy and any(case["prompt_tokens"] == 262144 for case in plan["cases"]):
        raise ValueError("Natural-language accuracy is not supported for 256K")
    if args.with_accuracy:
        acc_key = program.build_key(args.tp, mode, storage, layout=layout, natural=True)
        acc_dir = program.compile_model(work, model, acc_key, args.tp, natural=True)
        for i, case in enumerate(plan["cases"]):
            specs = model.build_tensor_specs(start_pos=case["anchor"], decode_steps=steps)
            if i == 0:
                acc_compiled = program.open_program(acc_dir, program.run_config(range(args.tp)), acc_key, specs, storage)
            else:
                program.validate_abi(acc_compiled, specs, storage)
        plan["accuracy_build_id"] = acc_key
    _write(work / "plan.json", plan)
    print(f"Ready · {mode} TP{args.tp} · {len(plan['cases'])} cases · {work / 'plan.json'}")


def _prepare_accuracy(args):
    work = args.workdir.resolve()
    plan = json.loads((work / "plan.json").read_text())
    if plan["format"] != PLAN or not plan["cases"] or plan.get("routed_layout") not in ("native", "nz"):
        raise ValueError("Expected a prepared lowlat evaluation")
    if any(case.get("prompt_tokens") == 262144 for case in plan["cases"]):
        raise ValueError("Natural-language accuracy is not supported for 256K")
    check_scenario(plan)
    selected = _configure(args)
    if any(plan.get(k) != v for k, v in selected.items()):
        raise ValueError("The selected component versions or mode changed. Rerun prepare.")
    if plan.get("simpler_commit") != program.SIMPLER_COMMIT:
        raise ValueError("The lowlat Simpler pin changed. Rerun prepare with the pinned A5 runtime.")
    program.check_simpler()
    tp, mode, storage = plan["tp"], plan["mode"], plan["engram_storage"]
    layout = program.routed_layout(selected["version_mode"], plan["routed_layout"])
    model = program.load_entry(tp, mode, storage, layout=layout)
    acc_key = program.build_key(tp, mode, storage, layout=layout, natural=True)
    acc_dir = program.compile_model(work, model, acc_key, tp, natural=True)
    steps = plan["warmup"] + plan["rounds"]
    for i, case in enumerate(plan["cases"]):
        specs = model.build_tensor_specs(start_pos=case["anchor"], decode_steps=steps)
        if i == 0:
            acc_compiled = program.open_program(acc_dir, program.run_config(range(tp)), acc_key, specs, storage)
        else:
            program.validate_abi(acc_compiled, specs, storage)
    plan["accuracy_build_id"] = acc_key
    _write(work / "plan.json", plan)
    print(f"Ready (accuracy) · {mode} TP{tp} · build {acc_key[:12]} · {work / 'plan.json'}")


def _load_cases(args, work, plan, model):
    import torch

    warmup, rounds = _sizes(args, plan)
    total = warmup + rounds
    if total > plan["warmup"] + plan["rounds"]:
        raise ValueError("Requested steps exceed the prepared KV headroom. Prepare again with more steps")
    if plan.get("converter") != _sha(Path(__file__).with_name("snapshot.py")):
        raise ValueError("The snapshot converter changed. Rerun prepare")
    cases = []
    indices = args.cases or range(len(plan["cases"]))
    if max(indices) >= len(plan["cases"]):
        raise ValueError("Case index exceeds the number of prepared requests")
    for index in indices:
        saved = plan["cases"][index]
        specs = model.build_tensor_specs(start_pos=saved["anchor"], decode_steps=plan["warmup"] + plan["rounds"])
        path = work / "inputs" / (saved["input_sha256"] + ".pt")
        if _sha(path) != saved["input_sha256"]:
            raise ValueError("Prepared inputs have changed")
        data = torch.load(path, weights_only=True, map_location="cpu")
        meta = data["metadata"]
        if meta.get("prompt_tokens") not in SUPPORTED_CONTEXTS or {**meta, "input_sha256": saved["input_sha256"]} != saved:
            raise ValueError("Input metadata disagrees with plan")
        if args.temperature is not None:
            if not math.isfinite(args.temperature) or args.temperature < 0:
                raise ValueError("Invalid temperature")
            meta["temperature"] = args.temperature
            data["tensors"]["sampling_temperatures"].fill_(args.temperature)
        if args.seed is not None:
            if not -(2**31) <= args.seed < 2**31:
                raise ValueError("Use a signed 32-bit seed")
            meta["seed"] = args.seed
            data["tensors"]["sampling_seeds"].fill_(args.seed)
        meta.update(warmup=warmup, rounds=rounds, steps=total, case_index=index)
        cases.append((data, specs))
    return cases


def _check_dataset_plan(plan, directory=None):
    from scripts.v41_dspark_eval.dataset_kv import verified_snapshot

    directory = _dataset_directory(directory)
    if plan.get("dataset_id") != dataset.default_directory().name or not plan.get("cases"):
        raise ValueError("Expected the released TP8 prompt dataset. Rerun prepare")
    verified = {}
    seen = set()
    for case in plan["cases"]:
        length, rank, request = case.get("prompt_tokens"), case.get("rank"), case.get("request")
        if (type(length) is not int or length not in SUPPORTED_CONTEXTS or type(rank) is not int or not 0 <= rank < TP
                or type(request) is not int or request != 0 or (length, rank) in seen):
            raise ValueError("Expected distinct TP8 dataset cases with one request per rank")
        seen.add((length, rank))
        if length == 262144:
            if case.get("snapshot_validation") != "custom_256k_performance":
                raise ValueError("256K requires an explicit performance snapshot")
            for key in ("dataset_id", "prompt_sha256", "snapshot_id", "checkpoint_identity",
                        "capture_pins", "serving_build", "model_source_identity"):
                if not case.get(key):
                    raise ValueError("256K performance snapshot is missing binding metadata")
            continue
        if length not in verified:
            _, verified[length] = verified_snapshot(directory, plan["checkpoint_identity"], length)
        checked = verified[length]
        if plan["dataset_id"] != checked["dataset_id"] or any(
            case.get(key) != checked[key]
            for key in ("dataset_id", "prompt_sha256", "snapshot_id", "checkpoint_identity",
                        "capture_pins", "serving_build", "model_source_identity")
        ):
            raise ValueError("TP8 plan differs from the locked dataset capture")


def _output(args):
    return args.output_dir or args.workdir.resolve() / "runs" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")


def _result_directory(args):
    output = _output(args)
    if args.log_file is None:
        output.mkdir(parents=True, exist_ok=False)
    else:
        # Only the launcher may have created this directory, solely for its private log.
        log = output / "display-lowlat.log"
        if (args.log_file != log or os.environ.get("V41_EVAL_LOG_FILE") != str(log.resolve())
                or output.is_symlink() or log.is_symlink() or not log.is_file() or list(output.iterdir()) != [log]):
            raise ValueError("Expected a new lowlat output directory with only the active transcript")
    return output


def launch_cli(script: Path, argv: list[str]):
    """Keep logging in a separate process so worker forks have no log-draining thread."""
    if not argv or argv[0] not in ("perf", "run", "accuracy"):
        return main(argv)
    from scripts.v41_dspark_eval.terminal import launch

    args = parser().parse_args(argv)
    if args.log_file is not None:
        return main(argv)
    output = _output(args)
    output.mkdir(parents=True, mode=0o700, exist_ok=False)
    if args.output_dir is None:
        argv = [*argv, "--output-dir", str(output)]
    return launch(script, [*argv, "--log-file", str(output / "display-lowlat.log")])


def _accuracy(args):
    work = args.workdir.resolve()
    plan = json.loads((work / "plan.json").read_text())
    if plan["format"] != PLAN or not plan["cases"] or plan.get("routed_layout") not in ("native", "nz"):
        raise ValueError("Expected a prepared lowlat evaluation")
    if any(case.get("prompt_tokens") == 262144 for case in plan["cases"]):
        raise ValueError("Natural-language accuracy is not supported for 256K")
    check_scenario(plan)
    _check_dataset_plan(plan, getattr(args, "dataset_dir", None))
    selected = _configure(args)
    if any(plan.get(k) != v for k, v in selected.items()):
        raise ValueError("The selected component versions or mode changed. Rerun prepare.")
    if plan.get("simpler_commit") != program.SIMPLER_COMMIT:
        raise ValueError("The lowlat Simpler pin changed. Rerun prepare with the pinned A5 runtime.")
    program.check_simpler()
    tp, mode, storage = plan["tp"], plan["mode"], plan["engram_storage"]
    if not args.device or len(args.device) != tp:
        raise ValueError(f"Pass {tp} allocated devices with -d or TASK_DEVICE")
    if os.environ.get("TASK_DEVICE") and set(args.device) != set(_integers(os.environ["TASK_DEVICE"])):
        raise ValueError("Requested devices differ from the allocation")
    if args.min_tokens < 1:
        raise ValueError("--min-tokens must be positive")
    layout = program.routed_layout(selected["version_mode"], plan["routed_layout"])
    model = program.load_entry(tp, mode, storage, layout=layout)
    acc_key = program.build_key(tp, mode, storage, layout=layout, natural=True)
    if plan.get("accuracy_build_id") != acc_key or not (work / "artifacts" / acc_key).is_dir():
        raise ValueError(
            "Missing prebuilt natural-accept accuracy program. "
            "Run `prepare --with-accuracy` or `prepare-accuracy` on CPU first."
        )
    args.temperature, args.seed = None, None
    cases = _load_cases(args, work, plan, model)
    config = program.run_config(args.device)
    compiled = program.open_program(work / "artifacts" / acc_key, config, acc_key, cases[0][1], storage)
    for _, specs in cases[1:]:
        program.validate_abi(compiled, specs, storage)
    from scripts.v41_dspark_eval.data_io import checkpoint_identity
    from .accuracy import ACCURACY_FORMAT, run_natural_accuracy, write_accuracy_report
    from .weights import WeightPack

    checkpoint = Path(plan["checkpoint"])
    pack = WeightPack(Path(plan["weights_dir"]), checkpoint, cases[0][1], layout=layout)
    if pack.identity != plan["weight_id"] or checkpoint_identity(checkpoint) != plan["checkpoint_identity"]:
        raise ValueError("The checkpoint or TP weight pack changed after preparation")

    from pypto.runtime import distributed_runner
    from scripts.v41_dspark_eval.runtime import worker_capacity_at_init
    from scripts.v41_runtime import registered_orchestration

    output = _result_directory(args)
    trace = output / "strace.log"
    print(f"TP{tp} · {mode} · natural accuracy · A5 {args.device} · routed {layout} · trace {trace}", flush=True)
    startup = getattr(distributed_runner, "_init_local_worker", None)
    with ExitStack() as stack:
        stack.enter_context(registered_orchestration())
        if startup and "prewarm_config" in inspect.signature(startup).parameters:
            stack.enter_context(worker_capacity_at_init())
        records = run_natural_accuracy(
            model, compiled, config, cases, pack, checkpoint, trace,
            min_tokens=args.min_tokens, eos_token_id=plan.get("eos"),
        )
    digest = hashlib.sha256(trace.read_bytes()).hexdigest()
    for row in records:
        row.update(
            format=ACCURACY_FORMAT, stage="accuracy", devices=list(args.device), trace=trace.name,
            trace_sha256=digest, **selected, simpler_commit=plan["simpler_commit"],
            build_id=acc_key, weight_id=plan.get("weight_id"), engram_storage=storage,
            routed_layout=layout, tp=tp, mode=mode,
        )
    write_accuracy_report(output, records, args.lang)
    print((output / "accuracy.md").read_text(encoding="utf-8"))
    print(f"Accuracy report · {output / 'accuracy.md'}")
    return int(any(not row["passed"] for row in records))


def _run(args):
    work = args.workdir.resolve()
    plan = json.loads((work / "plan.json").read_text())
    if plan["format"] != PLAN or not plan["cases"] or plan.get("routed_layout") not in ("native", "nz"):
        raise ValueError("Expected a prepared lowlat evaluation")
    check_scenario(plan)
    _check_dataset_plan(plan, getattr(args, "dataset_dir", None))
    selected = _configure(args)
    if any(plan.get(k) != v for k, v in selected.items()):
        raise ValueError("The selected component versions or mode changed. Rerun prepare.")
    if plan.get("simpler_commit") != program.SIMPLER_COMMIT:
        raise ValueError("The lowlat Simpler pin changed. Rerun prepare with the pinned A5 runtime.")
    program.check_simpler()
    tp, mode, storage = plan["tp"], plan["mode"], plan["engram_storage"]
    if args.two_inflight and not program.rank_arrays(storage):
        raise ValueError("--two-inflight requires latest mode and Device Engram")
    if not args.device or len(args.device) != tp:
        raise ValueError(f"Pass {tp} allocated devices with -d or TASK_DEVICE")
    if os.environ.get("TASK_DEVICE") and set(args.device) != set(_integers(os.environ["TASK_DEVICE"])):
        raise ValueError("Requested devices differ from the allocation")
    layout = program.routed_layout(selected["version_mode"], plan["routed_layout"])
    model = program.load_entry(tp, mode, storage, layout=layout)
    accept = program.replay_accept(model)
    if accept != plan["fixed_accept"]:
        raise ValueError(
            f"Lowlat fixed acceptance mismatch ({accept} vs prepared {plan['fixed_accept']}). Rerun prepare."
        )
    key = program.build_key(tp, mode, storage, layout=layout, fixed_accept=accept)
    if key != plan["build_id"]:
        raise ValueError(
            f"Lowlat build mismatch ({key[:12]} vs prepared {plan['build_id'][:12]}). "
            "Check the checkout, PYTHONPATH, LD_LIBRARY_PATH and toolchain, then rerun prepare if needed"
        )
    cases = _load_cases(args, work, plan, model)
    config = program.run_config(args.device)
    compiled = program.open_program(work / "artifacts" / key, config, key, cases[0][1], storage)
    for _, specs in cases[1:]:
        program.validate_abi(compiled, specs, storage)
    from scripts.v41_dspark_eval.data_io import checkpoint_identity
    from .weights import WeightPack

    checkpoint = Path(plan["checkpoint"])
    pack = WeightPack(Path(plan["weights_dir"]), checkpoint, cases[0][1], layout=layout)
    if pack.identity != plan["weight_id"] or checkpoint_identity(checkpoint) != plan["checkpoint_identity"]:
        raise ValueError("The checkpoint or TP weight pack changed after preparation")

    from pypto.runtime import distributed_runner
    from scripts.v41_dspark_eval.runtime import worker_capacity_at_init
    from scripts.v41_runtime import registered_orchestration
    from .session import run_cases

    output = _result_directory(args)
    trace = output / "strace.log"
    print(f"TP{tp} · {mode} · A5 {args.device} · routed {layout} · trace {trace}", flush=True)
    # Older PyPTO workers pass prewarm_config. Simpler now takes the ring
    # capacities in runtime_env at worker startup.
    startup = getattr(distributed_runner, "_init_local_worker", None)
    with ExitStack() as stack:
        stack.enter_context(registered_orchestration())
        if startup and "prewarm_config" in inspect.signature(startup).parameters:
            stack.enter_context(worker_capacity_at_init())
        records = run_cases(
            model, compiled, config, cases, pack, checkpoint, trace, check_replay=args.check_replay,
            pipelined=args.two_inflight, accept=accept,
        )
    digest = hashlib.sha256(trace.read_bytes()).hexdigest()
    for row in records:
        row.update(
            trace_sha256=digest, format=RESULT, **scenario_fields(accept), stage=args.command, devices=args.device, trace=trace.name,
            **selected, simpler_commit=plan["simpler_commit"],
            build_id=key, weight_id=plan.get("weight_id"),
            engram_storage=storage, routed_layout=layout,
            pack_checkpoint_bound=plan.get("pack_checkpoint_bound"), converter=plan.get("converter"),
        )
        row["summary"] = summarize(row["samples"], row["accepted_counts"][row["warmup"]:])
    _write(output / "results.json", records)
    return _report(output, records, args.lang)


def _report(output, records, lang, *, archive=False):
    write_report(output, records, lang, archive=archive)
    print((output / "report.md").read_text(encoding="utf-8"))
    print(f"Report · {output / 'report.md'}")
    return int(any((row["accuracy"] is not None and not row["accuracy"]["passed"])
                   or ("replay_digests" in row and row["step_digests"] != row["replay_digests"])
                   for row in records))


def main(argv=None):
    args = parser().parse_args(argv)
    if args.command == "sync":
        selected = _configure(args)
        _write(versions.sources_dir(args.workdir) / "resolved.json", versions.active_versions())
        print(json.dumps(selected, indent=2))
        return 0
    if args.command == "prepare":
        _prepare(args)
        return 0
    if args.command == "prepare-accuracy":
        _prepare_accuracy(args)
        return 0
    if args.command == "accuracy":
        return _accuracy(args)
    if args.command == "report":
        records = []
        for path in args.results:
            rows = json.loads((path / "results.json" if path.is_dir() else path).read_text())
            if not isinstance(rows, list) or not rows:
                raise ValueError(f"Expected a nonempty list of lowlat results in {path}")
            records.extend(rows)
        return _report(args.output_dir, records, args.lang, archive=args.archive)
    return _run(args)


if __name__ == "__main__":
    raise SystemExit(launch_cli(Path(__file__).resolve(), sys.argv[1:]))
