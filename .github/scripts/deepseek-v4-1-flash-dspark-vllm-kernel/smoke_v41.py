# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Run serial greedy requests on a single A5 DP8 / TP1 / EP8 host."""

import argparse
import json
import logging
import os
import re
from contextlib import contextmanager
from importlib import metadata
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import torch
import torch.distributed as dist
from v41_state import RANKS, ROWS, check_request


def _arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-class", default="v41_worker.V41Worker", help="Mixed decode worker")
    parser.add_argument(
        "--pre-record", action=argparse.BooleanOptionalAction,
        help="Record during engine warmup or on first decode (default: worker preset)",
    )
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--prompt", type=Path, action="append", required=True, help="One JSON array of token IDs")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--kv-bytes", type=int, default=1 << 30)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path, help="Compare all generated IDs to this native run")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--native", action="store_true", help="Keep both prefill and decode in vLLM")
    mode.add_argument("--decode", type=Path, help="Directory containing kernel.json")
    parser.add_argument("--sha256", help="Trusted digest printed by prepare_v41.py")
    parser.add_argument("--eager", action="store_true", help="Submit the PyPTO graph without capture")
    conversion = parser.add_mutually_exclusive_group()
    conversion.add_argument("--allow-requantize", action="store_true", help="Allow unbounded KV conversion error")
    conversion.add_argument("--exact-kv", action="store_true", help="Require exact decoded KV values")
    args = parser.parse_args()
    if args.repeat < 1 or args.kv_bytes <= 0:
        parser.error("Expected positive --repeat and --kv-bytes")
    inputs = [*args.prompt]
    if args.reference:
        inputs.append(args.reference)
    for path in inputs:
        if args.output.resolve() == path.resolve() or (
            args.output.exists() and path.exists() and args.output.samefile(path)
        ):
            parser.error(f"--output must not overwrite input {path}")
    if args.native:
        if args.eager or args.pre_record is not None or args.allow_requantize or args.exact_kv or args.sha256:
            parser.error("PyPTO graph options require --decode")
    else:
        if args.eager and args.pre_record:
            parser.error("--pre-record is incompatible with --eager")
        if not args.sha256 or not re.fullmatch("[0-9a-f]{64}", args.sha256):
            parser.error("Mixed mode requires an independent --sha256")
    args.worker = "auto" if args.native else args.worker_class
    return args


def _model(args):
    from vllm import LLM

    model = str(args.model.resolve(strict=True))
    return LLM(
        model=model, worker_cls=args.worker, distributed_executor_backend="external_launcher",
        data_parallel_size=RANKS, data_parallel_size_local=RANKS, tensor_parallel_size=1,
        enable_expert_parallel=True, enable_ep_weight_filter=True, seed=0, dtype="bfloat16",
        quantization="deepseek_v4_fp8", block_size=128, all2all_backend="allgather_reducescatter",
        language_model_only=True, max_num_seqs=1, max_model_len=256, max_num_batched_tokens=256,
        enable_prefix_caching=False, enable_chunked_prefill=True, async_scheduling=True,
        kv_cache_memory_bytes=args.kv_bytes, enforce_eager=True,
        speculative_config={"model": model, "method": "dspark", "num_speculative_tokens": ROWS - 1},
        engram_config={"cpu_offload": True, "dp_shared_memory": True},
        additional_config={
            **({"dspark_pre_record": args.pre_record} if args.pre_record is not None else {}),
            "enable_flashcomm1": True, "enable_shared_expert_dp": True,
            "multistream_engram_overlap": False, "multistream_dsv4_dsa_overlap": False,
        },
    )


def _poll(engine, group, step_error):
    """Combine the previous step status and the local work bit in one DP vote."""
    from dspark_kernel import rank_local_stage

    local = False
    error = step_error
    if error is None:
        try:
            # has_unfinished_requests() already reduces across DP. Read only
            # the local count so every rank votes once, even after an error.
            local = engine.get_num_unfinished_requests() > 0
        except Exception as exc:
            error = exc
    # MAX prioritizes a failed step over a failed poll, then work over idle.
    status = 3 if step_error is not None else 2 if error is not None else int(local)
    vote = torch.tensor([status], dtype=torch.int32, device="cpu")
    dist.all_reduce(vote, op=dist.ReduceOp.MAX, group=group)
    decision = vote.item()
    if decision >= 2:
        phase = "step" if decision == 3 else "poll"
        with rank_local_stage(group, f"{phase} V4.1 engine"):
            if status == decision:
                raise error
    if decision == 1 and not local:
        engine.should_execute_dummy_batch = True
    return decision == 1


def _drive(engine, owner, prompt, params, request_id, group):
    """Timestamp cumulative IDs once, where the offline engine exposes them."""
    from dspark_kernel import rank_local_stage

    tokens, arrivals = [], []
    reason = error = None
    started = perf_counter()
    with rank_local_stage(group, "submit V4.1 request"):
        if not engine.external_launcher_dp or engine.dp_group is not group:
            raise RuntimeError("Expected the external launcher's DP CPU group")
        if owner:
            engine.add_request(request_id, {"prompt_token_ids": prompt}, params)
    step_error = None
    while _poll(engine, group, step_error):
        try:
            outputs = engine.step()
            elapsed = perf_counter() - started
        except Exception as exc:
            # Every rank votes before the next step, including the final poll.
            step_error = exc
            continue
        # Output validation can wait until all scheduled steps are drained.
        if error is not None:
            continue
        try:
            for output in outputs:
                if not owner or output.request_id != request_id:
                    raise RuntimeError("Unexpected DP request output")
                if not output.outputs:
                    continue
                result, = output.outputs
                ids = list(result.token_ids)
                if ids[:len(tokens)] != tokens:
                    raise RuntimeError("Non-cumulative V4.1 output")
                arrivals.extend([elapsed] * (len(ids) - len(tokens)))
                tokens = ids
                reason = result.finish_reason
        except Exception as exc:
            error = exc
    duration = perf_counter() - started
    with rank_local_stage(group, "validate V4.1 output"):
        if error is not None:
            raise error
    return tokens, arrivals, reason, duration, started


def _generate(model, group, prompt, args, index, init_start):
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind

    if not args.native:
        model.collective_rpc("start_v41", args=(args.max_tokens,))
    owner = dist.get_rank(group) == 0
    params = SamplingParams(
        temperature=0, ignore_eos=True, max_tokens=args.max_tokens, detokenize=False,
        output_kind=RequestOutputKind.CUMULATIVE,
    )
    dist.barrier(group=group)
    tokens, arrivals, reason, elapsed, started = _drive(model.llm_engine, owner, prompt, params, str(index), group)
    receipts = []
    if not args.native:
        gathered = [None] * RANKS
        dist.all_gather_object(gathered, model.collective_rpc("finish_v41"), group=group)
        receipts = [r for local in gathered for r in local]
    if owner:
        return {
            "prompt_token_ids": prompt, "token_ids": tokens, "finish_reason": reason,
            "arrival_seconds": arrivals, "elapsed_seconds": elapsed, "ranks": receipts,
            "start_seconds": started - init_start,
        }
    return None


def _check(results, args):
    generation = 0
    for req in results:
        ids = req["token_ids"]
        if len(ids) != args.max_tokens or req["finish_reason"] != "length":
            raise ValueError("Unexpected output length or finish reason")
        if args.native:
            continue
        ranks = sorted(req["ranks"], key=lambda r: r["rank"])
        if [r["rank"] for r in ranks] != list(range(RANKS)):
            raise ValueError("Missing or duplicate rank receipt")
        # A prefill-only request never enters RequestState.begin().
        generation += int(len(ids) > 1)
        counts = ranks[0]["accepted_counts"]
        if any(r["accepted_counts"] != counts or r["generation"] != ranks[0]["generation"] for r in ranks):
            raise ValueError("Inconsistent V4.1 rank results")
        if any(type(r["generation"]) is not int or r["generation"] != generation for r in ranks):
            raise ValueError(f"Expected V4.1 generation {generation}")
        if (
            any(type(n) is not int or not 1 <= n <= ROWS for n in counts)
            or 1 + sum(counts) < len(ids) or (counts and 1 + sum(counts[:-1]) >= len(ids))
        ):
            raise ValueError(f"Inconsistent number of K{ROWS - 1} steps")
        # Only DP rank zero owns a live request. The native first token precedes decode.
        for receipt in ranks:
            if receipt["delivered_ids"] != ids[1:]:
                raise ValueError(f"Rank {receipt['rank']} received different V4.1 decode IDs")
    if args.reference:
        ref = json.loads(args.reference.read_text())
        if ref["worker"] != "auto" or ref["mode"] != "native":
            raise ValueError("Expected a --native reference")
        if ref.get("draft_tokens", 3) != ROWS - 1:
            raise ValueError("Reference DSpark width differs from the loaded graph")
        if ref["checkpoint"] != args.checkpoint:
            raise ValueError("Reference checkpoint differs from the loaded model")
        for i, (expected, actual) in enumerate(zip(ref["results"], results, strict=True)):
            if expected["finish_reason"] != actual["finish_reason"]:
                raise ValueError(f"Finish reason mismatch at request {i}")
            if actual["prompt_token_ids"] != expected["prompt_token_ids"]:
                raise ValueError(f"Prompt mismatch at request {i}")
            for j, (want, got) in enumerate(zip(expected["token_ids"], actual["token_ids"], strict=True)):
                if want != got:
                    raise ValueError(f"Request {i}, token {j} differs from native: expected {want}, got {got}")


def _fingerprint(model):
    """Use the same config, index and shard metadata as the Serving loader."""
    from prepare_v41 import specialize
    from pypto_serving.model.deepseek_v41.weight_loader import DecodeWeightLayout, source_fingerprint

    layout = DecodeWeightLayout.from_lib(specialize("native_w13").target_fwd, tp_size=1)
    return source_fingerprint(model, layout)


def _versions():
    versions = {}
    for package in ("torch", "torch-npu", "pypto", "pypto-serving", "vllm", "vllm-ascend"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def _publish(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        staged = Path(directory) / "report.json"
        staged.write_text(json.dumps(report, indent=2) + "\n")
        staged.replace(path)


def _start_report(args):
    # torchrun sets RANK before the engine creates its DP group.
    if int(os.environ["RANK"]) != 0:
        return
    path = args.output
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise ValueError("Expected a regular output file")
    if path.exists():
        previous = json.loads(path.read_text())
        if (
            not isinstance(previous, dict) or "native_match" not in previous
            or not isinstance(previous.get("results"), list)
        ):
            raise ValueError("Refusing to replace an unrelated output file")


@contextmanager
def _finalize(action):
    try:
        yield
    except BaseException:
        try:
            action()
        except Exception:
            logging.exception("V4.1 finalization also failed")
        raise
    else:
        action()


def _save_report(report, args):
    # Leave the last valid report untouched if validation or staging fails.
    _check(report["results"], args)
    report["native_match"] = True if args.reference else None
    _publish(args.output, report)


def main():
    args = _arguments()
    _start_report(args)
    if not args.native:
        os.environ.update(
            DSPARK_V41_DECODE=str(args.decode.resolve(strict=True)),
            DSPARK_V41_SHA256=args.sha256,
            DSPARK_V41_MODE="eager" if args.eager else "capture",
            DSPARK_V41_REQUANTIZE="1" if args.allow_requantize else "0" if args.exact_kv else "bounded",
        )
    prompts = [json.loads(path.read_text()) for path in args.prompt]
    for ids in prompts:
        if not isinstance(ids, list):
            raise ValueError("Expected a JSON array of token IDs")
        check_request(ids, args.max_tokens)
    prompts *= args.repeat

    from vllm.distributed import get_dp_group

    started = perf_counter()
    model = _model(args)
    with _finalize(model.llm_engine.engine_core.shutdown):
        ready = perf_counter() - started
        group = get_dp_group().cpu_group
        if dist.get_world_size(group) != RANKS:
            raise RuntimeError("Run with one process per A5 device and eight DP ranks")
        owner = dist.get_rank(group) == 0
        results = [_generate(model, group, prompt, args, i, started) for i, prompt in enumerate(prompts)]
    if owner:
        args.checkpoint = _fingerprint(args.model)
        report = {
            "checkpoint": args.checkpoint, "draft_tokens": ROWS - 1,
            "worker": args.worker, "sha256": args.sha256, "allow_requantize": args.allow_requantize,
            "pre_record_override": args.pre_record,
            "kv_conversion": None if args.native else os.environ["DSPARK_V41_REQUANTIZE"],
            "mode": "native" if args.native else os.environ["DSPARK_V41_MODE"],
            "results": results, "versions": _versions(), "init_seconds": ready, "kv_bytes": args.kv_bytes,
        }
        _save_report(report, args)


if __name__ == "__main__":
    main()
