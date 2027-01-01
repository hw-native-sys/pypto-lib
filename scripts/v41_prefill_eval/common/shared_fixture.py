# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Prepare a private shared-memory input bank for six device calls."""

import argparse
import os
import pickle
import sys
import time
from multiprocessing.reduction import ForkingPickler
from pathlib import Path

import torch
import torch.multiprocessing as mp


def stage_source(entry):
    source = entry.read_text()
    marker = "        embedding_weight = torch.full("
    if source.count(marker) != 1 or not source.split(marker)[1].lstrip().startswith("(vocab_rows, D),"):
        raise ValueError("Unexpected embedding fixture layout")
    start = source.index(marker)
    stop = source.index("        # Use nonsequential, repeated IDs", start)
    source = (
        source[:start]
        + '        embedding_weight = torch.empty((vocab_rows, D), dtype=torch.bfloat16, device="meta")\n'
        + source[stop:]
    )
    marker = "    resident_inputs = set()"
    assert source.count(marker) == 1
    source = source.replace(marker, "    expected_weights.update(weight_layouts)\n" + marker)
    old = "        if name in weight_layouts:"
    assert source.count(old) == 1
    return source.replace(
        old,
        """
        if name == "embedding_weight":
            shape, dtype = [RANKS, VOCAB, D], torch.bfloat16
            value = None
        elif name in weight_layouts:""".lstrip("\n"),
    )


def replay_heap(source, tokens):
    """Use the measured A5 linear heap for large cases, including the native 32K model."""
    if tokens < 8192:
        return source
    heap = 18 if tokens == 32768 else 16
    old = "SMOKE_RING_HEAP_BYTES = 4 * 1024**3"
    current = "heap = prefill_forward_ring_heap(specs)"
    if source.count(old) + source.count(current) != 1:
        raise ValueError("Unknown replay heap configuration")
    if current in source:
        return source.replace(current, f"heap = ({heap} * 1024**3,) * 4")
    return source.replace(old, f"SMOKE_RING_HEAP_BYTES = {heap} * 1024**3")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["stage", "run"])
    parser.add_argument("stage_dir", type=Path)
    parser.add_argument("entry", type=Path)
    parser.add_argument("args", nargs=argparse.REMAINDER)
    cli = parser.parse_args()
    stage_dir = cli.stage_dir.resolve()
    entry = cli.entry.resolve()
    tokens = int(Path("tokens").read_text())
    args = cli.args[1:] if cli.args[:1] == ["--"] else cli.args
    sys.path.insert(0, str(Path.cwd()))
    sys.path.insert(0, str(entry.parent))
    sys.argv = [str(entry), *args]

    diagnostic = os.getenv("PREFILL_CHIP_SWIMLANE") == "1"
    if cli.mode == "run" and not diagnostic:
        from simpler import task_interface

        capture = (Path.cwd() / "host").resolve()
        capture.mkdir(mode=0o700)
        capture.chmod(0o700)
        if task_interface._native_set_host_log_directory(str(capture)) != str(capture):
            raise RuntimeError("Host logging already attached to another replay")

    import golden
    from golden import TensorSpec, runner

    mp.set_sharing_strategy("file_system")
    torch.set_num_threads(8)
    stage_dir.mkdir(parents=True, exist_ok=True)

    expected_weights = set()
    if cli.mode == "stage":
        assert not (stage_dir / "ready").exists()
        assert not (stage_dir / "release").exists()

        def stage_run(*positional, **kwargs):
            # Adapt to the actual signature of golden.run in this revision.
            assert not positional
            assert not kwargs.get("golden_data")
            assert not kwargs.get("compile_only")
            specs = kwargs["specs"]
            cfg = runner.normalize_config(kwargs["config"])
            compiled = runner._reload_from_dir(Path(kwargs["runtime_dir"]), cfg)
            runner._validate_compiled_spec_abi(compiled, specs)

            tensors = {}
            schema = {}
            for spec in specs:
                if not isinstance(spec, TensorSpec):
                    continue
                k = spec.name
                shape = list(spec.shape)
                if k.startswith(("routed_w", "shared_w")):
                    schema[k] = (shape, spec.dtype, getattr(spec, "upload_shape", None))
                    print(k, schema[k], flush=True)
                    continue
                if k in ("compressed_cache", "index_cache", "index_scales"):
                    if tokens == 4096:
                        shape[2] = 1121
                    value = torch.empty(shape, dtype=spec.dtype).share_memory_()
                    value.view(torch.uint8).fill_(127 if k == "index_scales" else 0)
                elif tokens == 4096 and k == "main_map" and shape[-1] > 1:
                    shape[-1] = 1121 * 128
                    value = torch.full(shape, -1, dtype=spec.dtype).share_memory_()
                elif k in (
                    "wkv",
                    "wq_a",
                    "wq_b",
                    "wo_a",
                    "wo_b",
                    "lm_head_weight",
                    "embedding_weight",
                    "engram_wkv",
                ):
                    value = torch.empty(shape, dtype=spec.dtype).share_memory_()
                else:
                    value = spec.create_tensor().cpu().contiguous().share_memory_()
                tensors[k] = value
                print(k, list(value.shape), value.dtype, value.nbytes, flush=True)
            assert all(t.is_shared() and t.is_contiguous() for t in tensors.values())
            from align import align

            align(tensors, expected_weights)
            with (stage_dir / "inputs.pkl").open("wb") as stream:
                stream.write(ForkingPickler.dumps((tensors, schema)))
            (stage_dir / "ready").touch()
            print("Shared inputs ready", flush=True)
            while not (stage_dir / "release").exists():
                time.sleep(1)
            raise SystemExit(0)

        golden.run = stage_run
        runner.run = stage_run
    else:
        from pypto.runtime import runner as runtime_runner
        from pypto.runtime._prebuilt import BuildKind, read_prebuilt

        def verified_runtime_dir(runtime_dir, *, compile_label, platform):
            path = Path(runtime_dir)
            read_prebuilt(path, platform, BuildKind.DISTRIBUTED)
            print(f"[RUN] Verified Prefill prebuilt binaries: {path}", flush=True)
            return path

        def defer_swimlane_conversion(work_dir, disp_dir, records, **kwargs):
            print(f"Raw swimlane ready: {records}", flush=True)

        runner._setup_runtime_dir = verified_runtime_dir
        if diagnostic:
            runtime_runner._generate_swimlane = defer_swimlane_conversion

        with (stage_dir / "inputs.pkl").open("rb") as stream:
            tensors, schema = pickle.load(stream)
        from align import experts, sampling, validate_aligned

        sampling(tensors)
        packed = experts(tensors, schema)
        from init_engram import install_engram_initializer

        audit = install_engram_initializer()
        from align import protect_history

        restore = protect_history(tensors, diagnostic=diagnostic)
        from pypto.runtime.distributed_runner import DistributedWorker

        original_call = DistributedWorker.__call__

        def replay(self, *args, **kwargs):
            count = 1 if Path("accuracy-only").exists() else 6
            for step in range(1, count + 1):
                if restore is not None:
                    restore()
                print(f"[REPEAT] begin step {step}", flush=True)
                result = original_call(self, *args, **kwargs)
                print(f"[REPEAT] end step {step}", flush=True)
            return result

        DistributedWorker.__call__ = replay
        assert all(t.is_shared() and t.is_contiguous() for t in (*tensors.values(), *packed.values()))

        def prepare_inputs(
            specs,
            tensor_specs,
            scalar_specs,
            data_dir,
            work_dir,
            save_data,
            require_outputs=True,
            *,
            replay=None,
            return_tensors=False,
        ):
            assert replay is None
            # The live harness still owns its validation and scalar setup.
            assert data_dir is None
            assert set(tensors) == {s.name for s in tensor_specs}
            for spec in tensor_specs:
                value = tensors[spec.name]
                assert tuple(value.shape) == tuple(spec.shape), spec.name
                assert value.dtype == spec.dtype, spec.name
            return tensors, runner._effective_scalar_specs(scalar_specs, None)

        def prepared_packed(compiled, specs, actual_tensors):
            assert actual_tensors is tensors
            for spec in specs:
                if isinstance(spec, TensorSpec) and spec.name in packed:
                    value = packed[spec.name]
                    assert tuple(value.shape) == tuple(spec.upload_shape)
                    assert value.dtype == spec.dtype
            return packed

        runner._prepare_inputs = prepare_inputs
        runner._packed_resident_inputs = prepared_packed

    if cli.mode == "stage":
        from align import rolling_layout

        source = stage_source(entry)
        key = "    rank_values = []"
        assert source.count(key) == 1
        source = source.replace(key, "    window_table = rolling_layout(request_capacity)\n" + key)
        layout = "request_capacity=request_capacity, max_seq_len=max_seq_len,"
        if source.count(layout) != 2:
            raise ValueError("Unexpected prefill window layout")
        source = source.replace(
            layout,
            "request_capacity=request_capacity, max_seq_len=max_seq_len, window_block_table=window_table,",
        )
        namespace = {
            "__name__": "__main__",
            "__file__": str(entry),
            "rolling_layout": rolling_layout,
            "expected_weights": expected_weights,
        }
        exec(compile(source, str(entry), "exec"), namespace)
        return

    def prepared_specs(names):
        assert set(names) == set(tensors)
        specs = []
        for name in names:
            value = tensors[name]
            spec = TensorSpec(name, list(value.shape), value.dtype, init_value=value)
            if name in packed:
                spec.resident = "stacked"
                spec.upload_shape = list(packed[name].shape)
                spec.pack_for_upload = lambda inputs, key=name: packed[key]
            specs.append(spec)
        return specs

    source = replay_heap(entry.read_text(), tokens)
    if tokens == 32768:
        # HBG uses a linear heap in the native runtime. The generic configuration
        # layer applies a power-of-two constraint intended for the ring allocator.
        from pypto.runtime.runner import RunConfig

        original_validate = RunConfig._validate_ring_overrides
        hbg_heap = 18 << 30

        def validate_hbg_heap(config):
            sizes = config.ring_heap
            if not isinstance(sizes, (list, tuple)) or tuple(sizes) != (hbg_heap,) * 4:
                return original_validate(config)
            config.ring_heap = None
            try:
                original_validate(config)
            finally:
                config.ring_heap = list(sizes)

        RunConfig._validate_ring_overrides = validate_hbg_heap
    draft = tokens <= 8192
    specification = f"specs = build_tensor_specs(args, dspark={draft}, max_seq_len=max_seq_len)"
    assert source.count(specification) == 1
    names = "DSPARK_PREFILL_TENSORS" if draft else "PREFILL_TENSORS"
    source = source.replace(specification, f"specs = prepared_specs({names})")
    namespace = {"__name__": "__main__", "__file__": str(entry), "prepared_specs": prepared_specs}
    source = (
        source[: source.index("    if result.passed and not args.compile_only:")]
        + """
    if not result.passed:
        raise RuntimeError(result.error)
    validate_aligned(result.tensors, tensors, audit, DRAFT_CACHE_SENTINEL)
    if Path("accuracy-only").exists():
        from align import save_prefill_handoff

        save_prefill_handoff(result.tensors)
"""
    )
    namespace.update(validate_aligned=validate_aligned, tensors=tensors, audit=audit)
    from v41_runtime import registered_orchestration

    with registered_orchestration():
        exec(compile(source, str(entry), "exec"), namespace)
    if not diagnostic and not task_interface._flush_host_log(5000):
        raise RuntimeError("Prefill Host trace did not flush")


if __name__ == "__main__":
    main()
