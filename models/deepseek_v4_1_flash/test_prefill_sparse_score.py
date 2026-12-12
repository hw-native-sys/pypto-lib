# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Check two consecutive A5 HBG Prefill metadata and sparse-score passes on one device.

From the repository root in the configured PyPTO environment:
    python models/deepseek_v4_1_flash/test_prefill_sparse_score.py --submit

This prepares the kernels and inputs off device and uses task-submit for at most 165 seconds.
Without a queue, use --prepare-only on the build host and --runtime-dir DIR --device N on A5.
The original single-pass reproducer failed with SCHEDULER_TIMEOUT (-100) / 507018.
The second pass changes the key ranges to catch stale producer inputs even when the graph returns.
All valid logits in both passes must equal 4096. No checkpoint or retained cache is needed.
"""

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pypto.language as pl
import torch
from golden import TensorSpec, run
from pypto.ir import DistributedConfig

from indexer_ops import CANDIDATE_TOPK_BLOCKS, PrefillSparseLayout, _prefill_sparse_prepare, _prefill_sparse_score

Q, K = 1024, 2048
BLOCKS = CANDIDATE_TOPK_BLOCKS
WIDTH = BLOCKS * 8
SECOND_END = 1536
CORES, PRODUCERS, SCHEDULERS = 32, 64, 2
_layout = PrefillSparseLayout(Q, BLOCKS, CORES)
PHYSICAL, OUTPUTS, SCHEDULE = _layout.physical_offset, _layout.kv_split_outputs_offset, _layout.schedule_offset
META_BYTES = (_layout.size_bytes + 511) // 512 * 512


@pl.jit.inline(auto_scope=False)
def _score_pass(
    ids: pl.Tensor, ks: pl.Tensor, ke: pl.Tensor, q: pl.Tensor, q_sf: pl.Tensor,
    kv: pl.Tensor, kv_sf: pl.Tensor, weights: pl.Tensor, metadata: pl.Tensor, logits: pl.Tensor,
    ready: pl.Scalar[pl.TASK_ID],
):
    with pl.spmd(PRODUCERS, name_hint="prefill_sparse_produce", deps=[ready]) as produced:
        _prefill_sparse_prepare(
            ids, ks, ke, metadata, Q, K, BLOCKS, PHYSICAL, OUTPUTS, SCHEDULE, PRODUCERS, SCHEDULERS, CORES, 0,
        )
    with pl.spmd(SCHEDULERS, name_hint="prefill_sparse_schedule", deps=[produced]) as scheduled:
        _prefill_sparse_prepare(
            ids, ks, ke, metadata, Q, K, BLOCKS, PHYSICAL, OUTPUTS, SCHEDULE, PRODUCERS, SCHEDULERS, CORES, 1,
        )
    with pl.spmd(CORES, name_hint="prefill_sparse_logits", deps=[scheduled]) as scored:
        logits = _prefill_sparse_score(q, q_sf, kv, kv_sf, weights, metadata, logits, K)
    return scored, metadata, logits


@pl.jit
def prefill_sparse_score_handoff(
    ids: pl.Tensor[[Q, BLOCKS], pl.INT32], ks: pl.Tensor[[Q], pl.INT32], ke: pl.Tensor[[Q], pl.INT32],
    ke2: pl.Tensor[[Q], pl.INT32], q: pl.Tensor[[Q, 2048], pl.UINT8], q_sf: pl.Tensor[[Q * 32, 4], pl.UINT8],
    kv: pl.Tensor[[K, 64], pl.UINT8], kv_sf: pl.Tensor[[K, 4], pl.UINT8], weights: pl.Tensor[[Q, 32], pl.BF16],
    metadata: pl.InOut[pl.Tensor[[META_BYTES], pl.UINT8]], logits: pl.Out[pl.Tensor[[Q, WIDTH], pl.BF16]],
    logits2: pl.Out[pl.Tensor[[Q, WIDTH], pl.BF16]],
):
    ready = pl.system.task_invalid()
    first, metadata, logits = _score_pass(ids, ks, ke, q, q_sf, kv, kv_sf, weights, metadata, logits, ready)
    _, metadata, logits2 = _score_pass(ids, ks, ke2, q, q_sf, kv, kv_sf, weights, metadata, logits2, first)
    return metadata, logits, logits2


def candidate_ids():
    blocks = torch.arange(BLOCKS, dtype=torch.int32).expand(Q, -1)
    return torch.where(blocks < SECOND_END // 8, blocks, -1)


def specs():
    # E2M1 nibbles 0x2 and UE8M0 scale 127 both encode 1.
    return [
        TensorSpec("ids", [Q, BLOCKS], torch.int32, init_value=candidate_ids),
        TensorSpec("ks", [Q], torch.int32), TensorSpec("ke", [Q], torch.int32, init_value=lambda: torch.arange(1, Q + 1, dtype=torch.int32)),
        TensorSpec("ke2", [Q], torch.int32, init_value=SECOND_END),
        TensorSpec("q", [Q, 2048], torch.uint8, init_value=0x22), TensorSpec("q_sf", [Q * 32, 4], torch.uint8, init_value=127),
        TensorSpec("kv", [K, 64], torch.uint8, init_value=0x22), TensorSpec("kv_sf", [K, 4], torch.uint8, init_value=127),
        TensorSpec("weights", [Q, 32], torch.bfloat16, init_value=1),
        TensorSpec("metadata", [META_BYTES], torch.uint8), TensorSpec("logits", [Q, WIDTH], torch.bfloat16),
        TensorSpec("logits2", [Q, WIDTH], torch.bfloat16),
    ]


def check_logits(directory):
    lengths = (torch.arange(1, Q + 1), torch.full((Q,), SECOND_END))
    for name, ends in zip(("logits", "logits2"), lengths, strict=True):
        logits = torch.load(directory / "actuals" / f"{name}.pt", weights_only=True, mmap=True)
        values = logits[:, :K][torch.arange(K)[None, :] < ends[:, None]]
        wrong = int(torch.count_nonzero(values != 4096))
        if wrong:
            raise RuntimeError(f"{name}: {wrong}/{values.numel()} valid logits differ from 4096")
        print(f"PASS {name}: {values.numel()} valid logits equal 4096", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--submit", action="store_true", help="prepare, queue a single A5 and validate off device")
    mode.add_argument("--prepare-only", action="store_true", help="compile and save inputs without a device")
    mode.add_argument("--runtime-dir", type=Path, help="replay a prepared artifact on the assigned device")
    parser.add_argument("--dump-only", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--device", type=int, default=int(os.getenv("TASK_DEVICE", "0")))
    args = parser.parse_args()
    config = dict(backend_type="a5", execution_mode=False,
                  distributed_config=DistributedConfig(device_ids=[args.device], num_sub_workers=0))
    common = dict(specs=specs(), config=config, golden_fn=None, a5_default_runtime="host_build_graph")
    os.environ["PYPTO_BENCH"] = "0"
    if args.runtime_dir is None:
        prepared = run(fn=prefill_sparse_score_handoff, prepare_only=True, save_data=True, **common)
        if not prepared.passed:
            raise SystemExit(prepared.error or "A5 preparation failed")
        directory = Path(prepared.work_dir).resolve()
        print(f"Prepared artifact: {directory}", flush=True)
        if args.prepare_only:
            return
    else:
        directory = args.runtime_dir.resolve()

    if args.submit:
        command = [sys.executable, str(Path(__file__).resolve()), "--runtime-dir", str(directory), "--dump-only"]
        env_args = [item for key in ("PATH", "PYTHONPATH", "LD_LIBRARY_PATH", "PTOAS_ROOT", "ASCEND_HOME_PATH",
                                     "ASCEND_OPP_PATH", "PYPTO_ROOT") if key in os.environ for item in ("--env", key)]
        result = subprocess.run(["task-submit", "--device", "auto", "--device-num", "1", "--max-time", "165",
                                 *env_args, "--run", shlex.join(command)], check=False)
        if result.returncode:
            raise SystemExit(result.returncode)
    else:
        os.environ["PYPTO_DUMP_ACTUALS"] = str(directory / "actuals")
        result = run(fn=None, runtime_dir=str(directory), golden_data=str(directory / "data"), **common)
        if not result.passed:
            raise SystemExit(result.error or "A5 dispatch failed")
        if args.dump_only:
            return  # The submitting process validates after the device allocation ends.
    check_logits(directory)


if __name__ == "__main__":
    main()
