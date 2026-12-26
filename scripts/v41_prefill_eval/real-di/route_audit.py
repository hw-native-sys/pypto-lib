# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Audit physical routing with the native MegaMoE receive counters."""

import json

import torch


@torch.inference_mode()
def audit_balanced_prefill(model, run_step, args, dp_rank: int) -> None:
    layers = [layer.mlp for layer in model.model.layers]
    report = []
    for module in layers:
        assert module.balanced_prefill and module.ep_rank == dp_rank
        module.balanced_decode_recv = torch.empty_like(module.sym_buffer.expert_recv_count)
    try:
        for step in range(1, 3):
            for module in layers:
                module.balanced_prefill_audit_rows = None
            run_step()
            torch.cuda.synchronize()
            for module in layers:
                rows = module.balanced_prefill_audit_rows
                assert rows is not None, (step, module.layer_idx)
                expanded = rows * module.num_topk
                received = module.balanced_decode_recv.cpu()
                expected = torch.zeros_like(received)
                for source in range(module.ep_size):
                    slots = torch.arange(expanded, device="cpu") + source * (expanded + 1)
                    experts = slots[slots % module.ep_size == dp_rank] // module.ep_size
                    expected[source] = (experts % module.num_local_physical_experts).bincount(
                        minlength=module.num_local_physical_experts
                    )
                if not torch.equal(received, expected):
                    raise RuntimeError(
                        f"Prefill route mismatch: rank={dp_rank} layer={module.layer_idx} {step=} {rows=} "
                        f"actual={received.sum(dim=1).tolist()} expected={expected.sum(dim=1).tolist()}"
                    )
                report.append(
                    {
                        "step": step,
                        "layer": module.layer_idx,
                        "rows": rows,
                        "routes_from_each_source": received.sum(dim=1).tolist(),
                        "routes_per_local_expert": received.sum(dim=0).tolist(),
                        "receive_counts_by_source_and_local_expert": received.tolist(),
                    }
                )
    finally:
        for module in layers:
            module.balanced_decode_recv = None
    path = args.tracing_path / f"prefill-rank{dp_rank}.route-audit.json"
    path.write_text(json.dumps(report, indent=2))
    print(
        f"Balanced prefill dispatch validated for {len(layers)} layers and 2 steps on rank {dp_rank}: {path}",
        flush=True,
    )
