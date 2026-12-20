# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Generate greedy DeepSeek V4 Flash tokens using native prefill and optional DSpark decode."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from config import DECODE_SEQ, NATIVE_DECODE
from dspark_loader import native_backbone_config
from vllm import LLM, SamplingParams


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--kernels", "--bundle", type=Path, help="Compiled DSpark bootstrap and decode kernels")
    mode.add_argument("--native", action="store_true", help="Use the native decode worker as a reference")
    parser.add_argument("--prompt", type=Path, required=True, help="JSON array of 128 vocabulary IDs")
    limit = NATIVE_DECODE.max_output_tokens
    parser.add_argument("--max-tokens", type=int, choices=range(1, limit + 1), default=limit, metavar=f"1..{limit}")
    parser.add_argument("--output", type=Path, required=True, help="Write the generated token IDs as JSON")
    parser.add_argument("--expected-runtime", choices=("tensormap_and_ringbuffer", "host_build_graph"))
    parser.add_argument("--warm-native-decode", action="store_true", help="Warm the native decode graph at startup before the DSpark handoff")
    parser.add_argument("--expert-staging", choices=("handoff", "device", "host"), default="handoff",
                        help="Convert expert weights at handoff or prepare resident decode banks at startup")
    args = parser.parse_args()
    if args.native and args.expert_staging != "handoff":
        parser.error("--expert-staging device/host requires --kernels")
    prompt = json.loads(args.prompt.read_text())
    if not isinstance(prompt, list) or len(prompt) != NATIVE_DECODE.prompt_tokens or any(type(t) is not int or t < 0 for t in prompt):
        parser.error("--prompt must contain an array of 128 nonnegative integer token IDs")
    worker = "NativeReferenceWorker" if args.native else "DSparkWorker"
    options = {"ascend_compilation_config": {"enable_npugraph_ex": False}}
    if args.kernels:
        options["dspark_expert_staging"] = args.expert_staging
        options.update(dspark_bundle=str(args.kernels.resolve()), dspark_decode_capture=True)
    # Ascend captures the native decode. DSpark records its own fused kernel after prefill.
    graph_config = {"mode": 0, "cudagraph_mode": "NONE"}
    if args.native or args.warm_native_decode:
        graph_config.update(
            cudagraph_mode="FULL_DECODE_ONLY", cudagraph_capture_sizes=[8], max_cudagraph_capture_size=8
        )
    started = perf_counter()
    engine = LLM(
        model=str(args.model.resolve()),
        hf_overrides=native_backbone_config,
        dtype="bfloat16",
        tensor_parallel_size=NATIVE_DECODE.ranks,
        enable_expert_parallel=True,
        load_format="dspark_w8a8",
        worker_cls=f"dspark_worker.{worker}",
        additional_config=options,
        kv_cache_memory_bytes=2 << 30,
        enforce_eager=not (args.native or args.warm_native_decode),
        max_model_len=NATIVE_DECODE.max_model_len,
        max_num_seqs=8,
        max_num_batched_tokens=256,
        enable_prefix_caching=False,
        enable_chunked_prefill=False,
        async_scheduling=False,
        block_size=128,
        gpu_memory_utilization=0.85,
        skip_tokenizer_init=True,
        compilation_config=graph_config,
    )
    init_seconds = perf_counter() - started
    try:
        sampling = SamplingParams(
            temperature=0, max_tokens=args.max_tokens, ignore_eos=True, detokenize=False
        )
        started = perf_counter()
        (result,) = engine.generate([{"prompt_token_ids": prompt}], sampling, use_tqdm=False)
        generate_seconds = perf_counter() - started
        tokens = list(result.outputs[0].token_ids)
        if len(tokens) != args.max_tokens:
            raise RuntimeError(f"Expected {args.max_tokens} tokens, received {len(tokens)}")
        if not args.native:
            steps = engine.collective_rpc("dspark_decode_steps")
            stats = engine.collective_rpc("dspark_runtime_stats")
            if len(stats) != NATIVE_DECODE.ranks or any(
                (args.expected_runtime is not None and runtime != args.expected_runtime)
                or replays != count
                for (runtime, replays), count in zip(stats, steps, strict=True)
            ):
                raise RuntimeError(f"Unexpected DSpark runtime or graph replay counts: {stats}, steps={steps}")
            print(f"Per-rank DSpark runtime and replays: {stats}", flush=True)
            # Native prefill produces one token. Each fused step accepts one to eight more.
            remaining = len(tokens) - 1
            min_steps = (remaining + DECODE_SEQ - 1) // DECODE_SEQ
            if len(steps) != NATIVE_DECODE.ranks or len(set(steps)) != 1 or not min_steps <= steps[0] <= remaining:
                raise RuntimeError(f"Unexpected DSpark decode steps across eight ranks: {steps}")
            print(f"Completed DSpark fused decode steps per rank: {steps}", flush=True)
        print(f"engine_init_seconds={init_seconds:.6f} generate_seconds={generate_seconds:.6f}", flush=True)
        args.output.write_text(json.dumps(tokens) + "\n")
    finally:
        engine.llm_engine.engine_core.shutdown()


if __name__ == "__main__":
    main()
