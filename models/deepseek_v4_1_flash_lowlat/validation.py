# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Shared CLI and offline compile validation for batch-one operators."""

import argparse
import re
from pathlib import Path

import torch
from golden import ScalarSpec, normalize_config
from models.deepseek_v4_1_flash_lowlat.decode_shapes import DecodeShape, TP_CHOICES, VERIFY_ROWS
from pypto.ir import DistributedConfig
from pypto.pypto_core import passes
from pypto.runtime.device_runner import _compile_and_assemble


def audit_collective_codegen(output, tp, mode):
    """Check synchronous readiness phases and the independent asynchronous domains."""
    from models.deepseek_v4_1_flash_lowlat.collectives import MESH_EARLY_DEFER, MESH_STRATEGY, PEERS_PER_WAIT

    hierarchical = mode == "mesh" and tp == 8 and MESH_STRATEGY >= 2
    early_mesh = mode == "mesh" and not hierarchical and MESH_EARLY_DEFER
    root = Path(output)
    orchestration = list(root.glob("next_levels/*/orchestration/*.cpp"))
    if len(orchestration) != 1:
        raise RuntimeError("expected one rank-local L2 orchestration")
    orch = orchestration[0]
    code = orch.read_text()
    host = (root / "orchestration/host_orch.py").read_text()
    if host.count("_submit_chip(orch,") != 1:
        raise RuntimeError("expected one rank-local L2 submission site")
    unit = orch.parent.parent
    if "host_tensor_indices" in (unit / "kernel_config.py").read_text():
        raise RuntimeError("epoch and position tensors must remain device-bound")

    fragments = re.split(r"^\s*// (?:Task \d+: |Spmd |Phase-fence barrier \d+: )", code, flags=re.M)
    producers = ("collective_put", "rs_reduce", "ag_put", "argmax_publish", "mx_projection_band",
                 "routed_w2", "moe_combine")
    peer_grids = ("collective_put", "ag_put", "argmax_publish", "release_lane")
    names = tuple(part.splitlines()[0] for part in fragments[1:])
    for name, task in zip(names, fragments[1:], strict=True):
        if name.startswith(producers) and ".set_allow_early_resolve(true)" not in task:
            raise RuntimeError(f"early-resolve flag missing on {name}")
        if name.startswith(peer_grids):
            grids = (1, 3) if hierarchical and name.startswith("collective_put") else (tp - 1,)
            if tp == 1 or not any(f".set_block_num({grid})" in task for grid in grids):
                raise RuntimeError(f"incorrect peer grid for {name}")
            if ".set_dependencies(" not in task:
                raise RuntimeError(f"explicit dependency missing on {name}")
        if name.startswith(("defer_ag_band", "defer_hier_group", "defer_peer_group")) and ".add_no_dep(" not in task:
            raise RuntimeError(f"deferred window must bypass implicit dependencies in {name}")

    def has_task(prefix):
        return any(name.startswith(prefix) for name in names)

    direct = ("mesh_reduce_and_hc_post", "mesh_reduce")
    gathered = ("ag_hc_post", "ag_read")
    if has_task("hc_post_band") or has_task("rs_put"):
        raise RuntimeError("found a serialized collective site")
    if mode == "rsag":
        if not has_task("rs_reduce") or not any(has_task(prefix) for prefix in gathered):
            raise RuntimeError("missing rank-ordered RS or full-width AG consumer")
    elif not any(has_task(prefix) for prefix in direct) or has_task("rs_reduce"):
        raise RuntimeError("missing one-hop rank-ordered Mesh consumer")

    if tp == 1:
        if any(has_task(prefix) for prefix in (*peer_grids, "defer_")):
            raise RuntimeError("TP1 contains remote communication or wait tasks")
        return
    waiter = "defer_hier_group" if hierarchical else "defer_peer_group"
    for prefix in ("collective_put", waiter):
        if not has_task(prefix):
            raise RuntimeError(f"missing {prefix} task")
    if mode == "rsag" and not has_task("ag_put"):
        raise RuntimeError("missing peer-wide AG publication")

    tasks = list(zip(names, fragments[1:], strict=True))
    publications = [task for name, task in tasks if name.startswith("collective_put")]
    consumers = [name for name in names if name.startswith(gathered if mode == "rsag" else direct)]
    if len(publications) != len(consumers) * (2 if hierarchical else 1):
        raise RuntimeError("expected one full-width consumer per collective publication")
    signals = set()
    for task in publications:
        writes = re.findall(r"\.add_(?:inout|output)\((\w+)\);", task)
        if len(writes) != 2:
            raise RuntimeError("expected an inbox and signal on collective_put")
        signals.add(writes[-1])
    wait_groups = 1 if hierarchical else (tp + PEERS_PER_WAIT - 2) // PEERS_PER_WAIT
    waiters_by_phase = ("defer_hier_group", "defer_ag_band") if hierarchical else ("defer_peer_group",)
    for signal in signals:
        is_signal_wait = f".add_no_dep({signal});"
        signal_writes = (f".add_inout({signal});", f".add_output({signal});")
        sites = [task for name, task in tasks if name.startswith(("collective_put", "ag_put"))
                 and any(write in task for write in signal_writes)]
        waiters = [task for name, task in tasks if name.startswith(waiters_by_phase) and is_signal_wait in task]
        if any(name.startswith("release_lane") and any(write in task for write in signal_writes)
               for name, task in tasks):
            raise RuntimeError(f"unexpected synchronous release on {signal}")
        if len(waiters) != len(sites) * wait_groups:
            raise RuntimeError(f"incorrect readiness waiter count on {signal}")
        for index, site in enumerate(sites):
            published = re.search(r"TaskId (published\w*) = \w+\.task_id\(\);", site)
            if not published:
                raise RuntimeError(f"missing publication task ID on {signal}")
            publication_edge = f"] = {published[1]};"
            if early_mesh:
                group = waiters[index * wait_groups:(index + 1) * wait_groups]
                watched = [re.search(r"TaskId (ready\w*) = \w+\.task_id\(\);", wait) for wait in group]
                if any(publication_edge in wait or code.index(wait) >= code.index(site) for wait in group):
                    raise RuntimeError(f"early Mesh watch must precede independent publication on {signal}")
                if not any(name.startswith(direct) and publication_edge in task and all(
                    watch and f"] = {watch[1]};" in task for watch in watched
                ) for name, task in tasks):
                    raise RuntimeError(f"Mesh consumer must join publication and all peer watches on {signal}")
            elif sum(publication_edge in waiter for waiter in waiters) != wait_groups:
                raise RuntimeError(f"readiness wait must follow publication on {signal}")
    if sum(name.startswith("engram_apply") for name in names) != sum(name.startswith("engram_gate") for name in names):
        raise RuntimeError("expected one full-width Engram apply per gate")
    for prefix in ("collective_put", "ag_put"):
        for kernel in (unit / "kernels/aiv").glob(prefix + "*.cpp"):
            body = kernel.read_text()
            data_end = body.find("TPUT")
            notify = body.find("TNOTIFY", data_end)
            if data_end < 0 or notify < 0 or "pipe_barrier(PIPE_ALL);" not in body[data_end:notify]:
                raise RuntimeError(f"payload visibility barrier missing in {kernel.name}")


def validate(entry, build, check, *, distributed=False, comm_modes=(), variants=None, audit=None,
             row_choices=VERIFY_ROWS):
    """Run independent CPU checks, PyPTO codegen, or CCEC assembly."""
    parser = argparse.ArgumentParser(description=entry.__doc__)
    parser.add_argument("-p", "--platform", choices=["a5"], default="a5")
    parser.add_argument("--tp", type=int, choices=TP_CHOICES, default=8)
    parser.add_argument("--rows", type=int, choices=row_choices, default=6)
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--runtime", choices=["percounter", "tmr"], default="percounter")
    parser.add_argument("--offline", action="store_true", help="Compile and link kernels with CCEC")
    if comm_modes:
        parser.add_argument("--audit-codegen", action="store_true")
        parser.add_argument("--comm-mode", choices=comm_modes, default=comm_modes[0])
    variants = variants or {}
    for name, values in variants.items():
        parser.add_argument("--" + name.replace("_", "-"), choices=values, type=type(values[0]), default=values[0])
    args = parser.parse_args()
    geometry = DecodeShape(args.tp, args.rows)
    if not args.compile_only and not args.offline:
        check(geometry)
        print(f"CPU golden checks passed (TP{geometry.tp}, rows={geometry.rows})")
        return
    cfg = {"backend_type": args.platform, "execution_mode": False}
    if distributed:
        cfg["distributed_config"] = DistributedConfig(device_ids=list(range(args.tp)))
    samples = [
        spec.to_python() if isinstance(spec, ScalarSpec) else torch.empty(spec.shape, dtype=spec.dtype)
        for spec in build(geometry)
    ]
    if comm_modes:
        samples.append(args.comm_mode)
    samples.extend(getattr(args, name) for name in variants)
    runtime = (passes.RuntimeKind.HOST_BUILD_GRAPH if args.runtime == "percounter"
               else passes.RuntimeKind.TENSORMAP_AND_RINGBUFFER)
    with passes.PassContext([], runtime=runtime):
        artifact = entry.compile(*samples, config=normalize_config(cfg))
    print(f"PyPTO/PTOAS compilation passed: {artifact.output_dir}")
    if comm_modes and args.audit_codegen:
        if audit is None:
            audit_collective_codegen(artifact.output_dir, args.tp, args.comm_mode)
        else:
            audit(artifact.output_dir, args)
        print("Collective codegen audit passed")
    if args.offline:
        units = sorted(Path(artifact.output_dir).rglob("kernel_config.py"))
        if not units:
            raise RuntimeError("no kernel_config.py found in the compiled graph")
        for unit in units:
            _compile_and_assemble(unit.parent, args.platform)
            print(f"CCEC compilation and linking passed: {unit.parent}")
