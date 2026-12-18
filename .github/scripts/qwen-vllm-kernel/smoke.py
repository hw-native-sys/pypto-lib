# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check native vLLM prefill followed by Lib decode in eager or capture."""

import argparse
import hashlib
import json
import os
from importlib.metadata import version
from pathlib import Path

# Equal-length France/Germany prompts keep B16 intact while exposing row swaps.
CASES = (
    ([785, 6722, 315, 9625, 374], [12095, 13, 3555, 374, 279, 6722, 315, 279]),
    ([785, 6722, 315, 9856, 374], [19846, 13, 576, 6722, 315, 9625, 374, 12095]),
)
OUTPUT_LENGTH = len(CASES[0][1])


def collect_cohort(llm, sampling, *, batch, cohort):
    """Check each DELTA stream independently of Engine output order."""
    engine = llm.llm_engine
    rows = {}
    cases = {}
    llm.sleep(level=0, mode="keep")
    # LLM.enqueue forces FINAL_ONLY; the Engine boundary preserves DELTA.
    for index in range(batch):
        request_id = f"qwen-{cohort}-{index}"
        rows[request_id] = {"request_id": request_id, "tokens": [], "finished": False, "finish_reason": None}
        cases[request_id] = CASES[index % len(CASES)]
        engine.add_request(request_id, {"prompt_token_ids": cases[request_id][0].copy()}, sampling)
    llm.wake_up(tags=["scheduling"])
    while engine.has_unfinished_requests():
        for result in engine.step():
            if result.request_id not in rows or result.prompt_token_ids != cases[result.request_id][0]:
                raise RuntimeError("unexpected request or prompt in Kernel output")
            expected = cases[result.request_id][1]
            row = rows[result.request_id]
            if row["finished"] or len(result.outputs) != 1 or result.outputs[0].index != 0:
                raise RuntimeError("duplicate terminal output or unexpected Kernel candidates")
            output = result.outputs[0]
            if not result.finished and output.finish_reason is not None:
                raise RuntimeError(f"nonterminal Kernel output has a finish reason: {result.request_id}")
            row["tokens"].extend(output.token_ids)
            if row["tokens"] != expected[:len(row["tokens"])]:
                raise RuntimeError(f"incorrect Kernel token stream: {result.request_id}")
            row["finished"] = result.finished
            row["finish_reason"] = output.finish_reason
            if result.finished and (output.finish_reason != "length" or row["tokens"] != expected):
                raise RuntimeError(f"incomplete Kernel request: {result.request_id}")
    if any(not row["finished"] for row in rows.values()):
        raise RuntimeError("Kernel Engine stopped before every request completed")
    return list(rows.values())


def run_requests(llm, sampling, *, batch, layers, device, capture, cohorts, async_scheduling=False):
    """Validate requests and worker audits, then retire the Engine on every exit."""
    engine = llm.llm_engine.engine_core
    processes = tuple(engine.resources.engine_manager.processes)
    request_streams = []
    previous = {"prepared": 0, "identity": 0}
    primary = None
    cleanup = None
    try:
        for cohort in range(cohorts):
            rows = collect_cohort(llm, sampling, batch=batch, cohort=cohort)
            request_streams.append(rows)
            (stats,) = llm.collective_rpc("kernel_stats")
            if stats["eager_timing"]:
                raise RuntimeError("eager timing cannot qualify a Kernel smoke run")
            if stats["device_id"] != device:
                raise RuntimeError(f"worker did not use the allocated physical device: {stats}")
            if stats["native_prefills"] != batch * (cohort + 1):
                raise RuntimeError(f"expected {batch * (cohort + 1)} native prefilled requests, got {stats}")
            steps = (OUTPUT_LENGTH - 1) * (cohort + 1)
            if stats["failed"] or stats["steps"] != steps or stats["audited_steps"] != steps:
                raise RuntimeError(f"expected {steps} successful audited decode steps, got {stats}")
            # Each short request uses one KV page per layer for both K and V.
            if stats["audited_address_ranges"] != steps * batch * layers * 2:
                raise RuntimeError(f"incomplete per-layer device address audit: {stats}")
            if capture and (stats["captures"], stats["replays"], stats["record_only_verified"]) != (1, steps, True):
                raise RuntimeError(f"expected one recording after eager warmup and {steps} actual replays, got {stats}")
            if async_scheduling:
                mode = "capture" if capture else "eager"
                counts = stats[f"{mode}_overlap"]
                for key, prior in previous.items():
                    if not counts or counts[key] <= prior:
                        raise RuntimeError(
                            f"async {mode} cohort {cohort + 1}: {key} did not increase from {prior}: {counts}"
                        )
                    previous[key] = counts[key]
    except BaseException as error:
        primary = error
        raise
    finally:
        try:
            try:
                if not engine.resources.engine_dead:
                    if primary is not None:
                        # A bad DELTA can leave decode active. Wait for idle before resetting the graph.
                        llm.sleep(level=0, mode="abort")
                    (cleanup,) = llm.collective_rpc("close_kernel")
            finally:
                engine.shutdown(timeout=60)
            if len(processes) != 1 or any(process.exitcode != 0 for process in processes):
                raise RuntimeError(f"unclean vLLM engine exit: {[process.exitcode for process in processes]}")
            if capture and cleanup != {"graph_reset": True, "pypto_reentered": True, "torch_usable": True}:
                raise RuntimeError(f"missing capture teardown receipt: {cleanup}")
        except BaseException as error:
            if primary is not None:
                raise primary from error
            raise
    cohort_outputs = [[row["tokens"] for row in rows] for rows in request_streams]
    return {
        "cohort_tokens": cohort_outputs,
        "tokens": cohort_outputs[-1],
        "request_streams": request_streams,
        **stats,
        "engine_exit_code": processes[0].exitcode,
        "cleanup": cleanup,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--runtime", choices=("tmr", "hbg"), required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("eager", "capture"), required=True)
    parser.add_argument("--async-scheduling", action="store_true")
    args = parser.parse_args()
    from torch_npu.npu import graphs
    from vllm import LLM, SamplingParams
    from vllm.config.compilation import CompilationConfig, CompilationMode, CUDAGraphMode
    from vllm.sampling_params import RequestOutputKind
    from qwen_model import BATCH, LAYERS, SMOKE_CACHE_PAGES

    # Native prefill keeps the validated vendor stack; only decode is replaced.
    packages = {
        "vllm": "0.20.2",
        "vllm-ascend": "0.20.2rc1",
        "torch": "2.10.0",
        "torch-npu": "2.10.0.post2",
        "triton-ascend": "3.2.1",
    }
    for package, expected in packages.items():
        actual = version(package).split("+", 1)[0]
        if actual != expected:
            raise RuntimeError(f"{package}: expected {expected}, found {actual}")
    capture = args.mode == "capture"
    metadata_path = Path((args.prepared / f"{args.runtime}-artifact.txt").read_text().strip())
    metadata_sha256 = hashlib.sha256(metadata_path.read_bytes()).hexdigest()
    if capture and hasattr(graphs, "_current_native_graph"):
        raise RuntimeError("the capture smoke requires stock Torch-NPU")
    compilation = CompilationConfig(mode=CompilationMode.NONE, cudagraph_mode=CUDAGraphMode.NONE)
    if capture:
        compilation = CompilationConfig(
            mode=CompilationMode.NONE,
            cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
            cudagraph_capture_sizes=[BATCH],
            max_cudagraph_capture_size=BATCH,
        )
    llm = LLM(
        model=str(args.model),
        dtype="bfloat16",
        enforce_eager=not capture,
        max_model_len=4096,
        max_num_seqs=BATCH,
        max_num_batched_tokens=4096,
        enable_prefix_caching=False,
        enable_chunked_prefill=False,
        async_scheduling=args.async_scheduling,
        scheduler_cls="qwen_scheduler.QwenAsyncScheduler" if args.async_scheduling else "qwen_scheduler.QwenScheduler",
        block_size=128,
        num_gpu_blocks_override=SMOKE_CACHE_PAGES,
        worker_cls="qwen_kernel_worker.CaptureWorker" if capture else "qwen_kernel_worker.KernelWorker",
        compilation_config=compilation,
        additional_config={
            "kernel": {
                "runtime": args.runtime,
                "cache": str(args.prepared.resolve() / "jit-cache"),
                f"experimental_async_{args.mode}": args.async_scheduling,
                f"{args.mode}_overlap": args.async_scheduling,
            },
            "ascend_compilation_config": {"enable_npugraph_ex": False},
        },
    )
    sampling = SamplingParams(
        temperature=0, max_tokens=OUTPUT_LENGTH, ignore_eos=True, output_kind=RequestOutputKind.DELTA,
    )
    cohorts = 2 if args.async_scheduling else 1
    acceptance = run_requests(
        llm, sampling, batch=BATCH, layers=LAYERS, device=int(os.environ["TASK_DEVICE"]),
        capture=capture, cohorts=cohorts, async_scheduling=args.async_scheduling,
    )
    result = {
        "mode": args.mode,
        "async_scheduling": args.async_scheduling,
        "runtime": args.runtime,
        "dispatch": "pypto.torch",
        "artifact_metadata_sha256": metadata_sha256,
        "requests": BATCH * cohorts,
        "cohorts": cohorts,
        "input_tokens_per_request": len(CASES[0][0]),
        "output_tokens_per_request": OUTPUT_LENGTH,
        **acceptance,
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
