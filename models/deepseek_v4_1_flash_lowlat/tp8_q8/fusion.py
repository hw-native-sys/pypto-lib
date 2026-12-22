# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Build the eight-step recurrence and contract the fixed TP8 layer chains.

The CPU first executes the original PyPTO builder with symbolic addresses.
A chain can then forward all dependencies outside its interval while each
operation keeps its original, fully evaluated tensor views and scalars."""

import re

from . import HOST
from .layout import RANKS, STEPS


def canonical(name):
    name = re.sub(r"(_spmd|_aiv|_aic|_\d+|__\d+)+$", "", name)
    return re.sub(r"_(cube|vector)$", "", name).lstrip("_")


REPLICA_FIELDS = (
    "active_widths",
    "x_hc",
    "target_hidden_padded",
    "state_cache_pool",
    "draft_head_hidden",
    "pre_mix",
    "position_ids",
    "state_tokens",
    "state_meta",
    "draft_ids",
    "confidences",
    "accepted_counts",
    "accepted_ids",
)


def repeat_step(code, signal, fid, mail_index):
    """Serialize the input roots on the previous TP8 publication."""
    groups, world = STEPS, RANKS
    name = "void aicpu_orchestration_entry(const ChipTaskArgs& orch_args) {"
    if code.count(name) != 1:
        raise ValueError("unexpected TP8 orchestration layout")
    body, ending = code.split(name)
    end = '\n}\n\n}  // extern "C"'
    if not ending.rstrip().endswith(end):
        raise ValueError("unexpected TP8 orchestration layout")
    inner = ending.rstrip()[: -len(end)]
    # The scratch row survives request restores. Join completed graph
    # replays as 1..8, 1..8, ... independently of token acceptance.
    if not 2 <= groups <= 255:
        raise ValueError("unexpected exchange phase range")
    for call in ("lookup_ngrams: lookup_rows", "draft_context: draft_exchange"):
        task = re.search(rf"// Spmd {call}\n    CoreTaskArgs (params_t\d+);", inner)
        if not task:
            raise ValueError(f"missing TP8 exchange at {call}")
        phase = f"{task[1]}.add_scalar((uint64_t)static_cast<int32_t>(1));"
        if inner.count(phase) != 1:
            raise ValueError(f"unexpected TP8 exchange arguments at {call}")
        inner = inner.replace(phase, f"{task[1]}.add_scalar(uint32_t(seq+1));")
    for output in ("ext_accepted_counts", "ext_accepted_ids"):
        exp = rf"const Tensor& {output} = (orch_args.tensor\(\d+\).ref\(\));"
        inner, n = re.subn(exp, rf"Tensor {output} = \1;\n    {output}.buffer.addr += 64UL * seq;", inner)
        if n != 1:
            raise ValueError("unexpected TP8 orchestration layout")
    # Both roots read the prior request state. No pointer or value in
    # a data-dependent retrieval can be reused from the preceding step.
    pat = r"(// Spmd (?:lookup_ngrams|decode_prepare_spmd|clear_hc_padding_spmd(?:_\d+)?): [^\n]+\n    CoreTaskArgs (params_t\d+);)"
    inner, n = re.subn(pat, r"\1\n    if (seq) \2.set_dependencies(&prior_step,1);", inner)
    if not 1 <= n <= 6:
        raise ValueError("unexpected TP8 orchestration layout")
    # Some graphs prefetch an Engram shard independently of decode_prepare.
    # Its first send must also wait for peer-local signal cleanup.
    inner = re.sub(r"(TaskId previous_engram_gate_inline\d+ = )TaskId::invalid\(\);", r"\1prior_step;", inner)
    # Output publication is an independent leaf alongside the signal clears.
    label = re.search(r"// Spmd decode_publish_spmd: decode_publish\n    CoreTaskArgs (params_t\d+);", inner)
    if not label:
        raise ValueError("missing decode publication")
    pat = rf"    (rt_submit_aiv_task\(\d+, {label[1]}\));"
    inner, n = re.subn(pat, r"    TaskId emitted_step=\1.task_id();", inner)
    if n != 1:
        raise ValueError("unexpected TP8 orchestration layout")
    if not (inner.rstrip().endswith(");") and "clear_lm_head_signals" in inner[-640:]):
        raise ValueError("unexpected TP8 orchestration layout")
    # The four clear tasks preserve the committed flag and write
    # five signal arrays. The comparison can reset those arrays after
    # reading the same commit edge and before publishing its vote.
    first_clear = re.search(r"    // Task \d+: clear_mesh_signals\n", inner)
    if not first_clear:
        raise ValueError("missing terminal signal resets")
    tail = inner[first_clear.start() :]
    names = re.findall(r"// Task \d+: (\w+)", tail)
    writes = re.findall(r"\.add_(?:output|inout)\(ext_(\w+)\)", tail)
    if names != ["clear_mesh_signals", "clear_mesh_signals_0", "clear_mesh_signals", "clear_lm_head_signals"]:
        raise ValueError("unexpected handoff task order")
    if writes != [
        "committed",
        "mesh_signal",
        "committed",
        "engram_signal",
        "committed",
        "lookup_signal",
        "committed",
        "sampling_logits_done",
        "markov_logits_done",
    ]:
        raise ValueError("unexpected handoff signal arguments")
    inner = inner[: first_clear.start()]
    body, n = re.subn(r"(expected_arg_count = )(\d+)", lambda m: m[1] + str(int(m[2]) + 1), body)
    if n != 1:
        raise ValueError("unexpected TP8 orchestration layout")
    extra_inputs = "gate.add_input(ext_accepted_ids); gate.add_input(ext_state_meta);"
    extra_outputs = f"gate.add_scalar(orch_args.scalar<uint64_t>({mail_index}));"
    fields = "\n    ".join(f"check.add_input(ext_{k});" for k in REPLICA_FIELDS)
    vote = f"""
    CoreTaskArgs check;
    check.launch_spec.set_block_num(64);
    check.launch_spec.set_require_sync_start(true);
    check.set_dependencies(&emitted_step,1);
    {fields}
    check.add_input(ext_committed);
    check.add_output(ext_mesh_signal);
    check.add_inout(ext_engram_signal);
    check.add_inout(ext_lookup_signal);
    check.add_inout(ext_sampling_logits_done);
    check.add_inout(ext_markov_logits_done);
    check.add_scalar(mesh_signal_ctx);
    check.add_scalar(rank);
    check.add_scalar(int32_t({world}));
    check.add_scalar(uint64_t({signal}));
    TaskId compared=rt_submit_aiv_task({fid + 1},check).task_id();"""
    footer = (
        vote
        + f"""
    CoreTaskArgs gate;
    gate.set_dependencies(&compared,1);
    gate.add_inout(ext_committed);
    gate.add_inout(ext_accepted_counts);
    {extra_inputs}
    gate.add_scalar(mesh_signal_ctx);
    gate.add_scalar(rank);
    gate.add_scalar(int32_t({world}));
    gate.add_scalar(uint32_t(seq+1));
    gate.add_scalar(uint64_t({signal}));
    {extra_outputs}
    prior_step=rt_submit_aiv_task({fid},gate).task_id();
    }}"""
    )
    return (
        body
        + name
        + "\n    TaskId prior_step=TaskId::invalid();\n"
        + f"    for (int seq=0;seq<{groups};++seq) {{"
        + inner
        + footer
        + end
        + "\n"
    )


# Run the exchange and FFN of an indexing layer in the same launch as
# the following reuse layers. Layers 36..39 retain the three intermediate
# DSpark snapshots in the same launch, before the next HC update.
CHAINS = (
    (0, 0),
    (1, 1),
    (2, 7),
    (8, 13),
    (14, 19),
    (20, 23),
    (24, 27),
    (28, 31),
    (32, 35),
    (36, 39),
    (40, 42),
)
TAILS = {a for a, _ in CHAINS}

OPERATIONS = (
    "up_hc",
    "latent_kv",
    "up_query",
    "query_rotate",
    "norm_rope_publish",
    "attn_output",
    "hc_four",
    "mhc_sinkhorn",
    "exchange",
    "up_hc",
    "shared_columns",
    "up_shared",
    "raw_scores",
    "select_gate",
    "compact_gate",
    "hc_four",
    "mhc_sinkhorn",
    "expert_chain",
    "exchange",
)
TENSOR_COUNTS = (7, 9, 6, 7, 6, 19, 3, 7, 9, 7, 8, 4, 3, 3, 4, 3, 7, 16, 9)
NSCALARS = (2, 0, 1, 0, 1, 0, 0, 0, 6, 2, 0, 0, 1, 1, 2, 0, 0, 0, 6)

OPS = len(OPERATIONS)


def _check_layer(layer, first, series):
    """Match the tensor layout and scalar fields consumed by layer_chain.cpp."""
    names = tuple(canonical(t["name"].split("+")[0]) for t in series)
    # The first two target layers and all three draft layers use
    # window attention. Only draft layers write seven KV rows.
    ops, tensors, scalars = OPERATIONS, TENSOR_COUNTS, NSCALARS
    if layer < 2:
        ops = ops[:5] + ("swa_out",) + ops[6:]
        tensors = tensors[:5] + (15,) + tensors[6:]
    if layer >= 40:
        ops = ops[:4] + ("spark_window", "spark_out") + ops[6:]
        tensors = tensors[:5] + (16,) + tensors[6:]
        scalars = scalars[:4] + (0,) + scalars[5:]
    if names != ops[first:]:
        raise ValueError(f"unexpected operations in layer {layer}: {names}")
    draft = layer >= 40
    rows, experts = (7, 128) if draft else (8, 384)
    epoch = 2 * layer + 2 + int(draft)
    collapse = int(layer not in (0, 13, 39, 42))
    expected = {0: [rows, 0], 2: [rows], 9: [rows, 1], 12: [experts], 13: [experts], 14: [rows, experts]}
    exchanges = {8: [epoch, rows, 8, 1], 18: [epoch + 1, rows, 8, collapse]}
    for op, task in enumerate(series, first):
        fields = task["scalars"]
        if (len(task["tensors"]), len(fields)) != (tensors[op], scalars[op]):
            raise ValueError(f"invalid argument count in layer {layer}, operation {op}")
        if op in exchanges and fields[1:5] != exchanges[op]:
            raise ValueError(f"invalid TP exchange in layer {layer}, operation {op}")
        if op in expected and fields != expected[op]:
            raise ValueError(f"unexpected scalars in layer {layer}, operation {op}")


# The preceding exchange produces the next layer's normalized input.
# Layer 14 runs the Engram lookup first, so it retains the standalone path.
INDEX_LAYERS = {2, 8, 20, 24, 28, 32, 36}


def _index_prologue(step, ends, layer):
    """Use spare descriptor slots before the indexed layer's first TP."""
    producer = step[ends[layer - 1]]
    section = step[ends[layer - 1] + 1 : ends[layer] - 10]
    tasks = [t for t in section if t["name"] != "-"]
    start = next(i for i, t in enumerate(tasks) if t["name"] == "up_hc")
    group = tasks[start : start + 4] + tasks[-2:]
    names = tuple(canonical(t["name"].split("+")[0]) for t in group)
    expected = ("up_hc", "latent_kv", "index_seed", "norm_rope_publish", "hc_four", "mhc_sinkhorn")
    if names != expected or group[0]["scalars"] != [8, 1] or group[3]["scalars"] != [8]:
        raise ValueError(f"unsupported index prologue at layer {layer}")
    if (
        group[0]["tensors"][:2] != producer["tensors"][7:9]
        or group[-2]["tensors"][0] != producer["tensors"][6]
    ):
        raise ValueError(f"index producer changed at layer {layer}")
    slots = (0, 1, 2, 4, 6, 7)
    for op, task in zip(slots, group, strict=True):
        layout = (12, 0) if op == 2 else (TENSOR_COUNTS[op], NSCALARS[op])
        if (len(task["tensors"]), len(task["scalars"])) != layout:
            raise ValueError(f"invalid arguments for {task['name']} at layer {layer}")
    return group[3]["t"], zip(slots, group, strict=True)


def _selected_call(whole, exchange):
    """Find the Q_B and selected attention producer for an indexed layer."""
    matches = [t for t in whole if canonical(t["name"].split("+")[0]) == "indexed_output"]
    if len(matches) != 1:
        raise ValueError("expected one indexed output before TP")
    op = matches[0]
    if len(op["tensors"]) != 24 or op["scalars"] or op["tensors"][23] != exchange["tensors"][0]:
        raise ValueError("unexpected indexed attention signature")
    return op["t"]


def _index_weights(step, start, stop, norm):
    """Bind the two weight-projection handles beside the index query."""
    section = step[start + 1 : stop - 10]
    (project,) = [t for t in section if canonical(t["name"].split("+")[0]) == "proj_idx_w"]
    (reduce,) = [t for t in section if canonical(t["name"].split("+")[0]) == "reduce_idx_w"]
    if (
        len(project["tensors"]) != 3
        or len(reduce["tensors"]) != 2
        or project["scalars"]
        or reduce["scalars"]
        or project["tensors"][0] != norm["tensors"][3]
        or reduce["tensors"][0] != project["tensors"][2]
        or project["t"] >= reduce["t"]
    ):
        raise ValueError("invalid weight projection at index refresh")
    return project["t"], reduce["t"]


def contract(graph):
    """Return the retained view indices and external incoming edges."""
    n = next(t["t"] + 1 for t in graph if t["name"] == "step_gate")
    if len(graph) != n * STEPS:
        raise ValueError("unexpected TP8 orchestration layout")
    step = graph[:n]
    edges = [
        t["t"]
        for t in step
        if t["name"].startswith("exchange") and t["scalars"][1] % 2 and t["scalars"][1] < 82
    ]
    if len(edges) != 40:
        raise ValueError("unexpected TP8 orchestration layout")
    # Zero marks a task that still goes to HBG. Other entries use one-based
    # operation indices into the dense 43-layer table. The high bits of
    # finish encode the local layer index and the low nibble is the chain
    # length at its terminal exchange.
    keep = [0] * n
    finish = [0] * n
    contraction = {}
    boundaries = {}
    all_ends = [t["t"] for t in step if t["name"].startswith("exchange")][1::2]
    if all_ends[:40] != edges or len(all_ends) != 43:
        raise ValueError("unexpected TP8 orchestration layout")
    for a, b in CHAINS:
        selected = []
        for layer in range(a, b + 1):
            start = all_ends[layer - 1] + 1 if layer else 0
            whole = [t for t in step[start : all_ends[layer] + 1] if t["name"] != "-"]
            first = 1 if layer in (0, 1, 40) else 8 if layer in TAILS else 0
            series = whole[-(OPS - first) :]
            if layer in (37, 38, 39):
                if len(whole) != OPS + 1 or canonical(whole[0]["name"]) != "capture_dspark_target_hidden":
                    raise ValueError(f"missing DSpark capture before layer {layer}")
                capture = whole[0]
                prior = step[all_ends[layer - 1]]
                if (
                    capture["scalars"] != [8, (layer - 37) * 5120]
                    or capture["tensors"][0] != prior["tensors"][6]
                ):
                    raise ValueError(f"unexpected DSpark capture layout at layer {layer}")
                # Negative indices add the hidden buffer to the previous
                # layer's HC record for relocation during binding.
                keep[capture["t"]] = -layer
                selected.append(capture["t"])
            elif not first and len(whole) != OPS:
                raise ValueError(f"unexpected prologue for reuse layer {layer}")
            if layer in INDEX_LAYERS or layer == 14:
                # Reserve a distinct negative range for the two views of
                # indexed attention, including the Engram-dependent layer.
                call = _selected_call(whole, series[0])
                keep[call] = -100 - layer
                selected.append(call)
            _check_layer(layer, first, series)
            if layer in (0, 1, 40):
                # Slot zero supplies the quantized input to latent_kv.
                # Its producer is followed by an independent plane_rms.
                quant, power = whole[-(OPS + 1) : -(OPS - 1)]
                if (
                    canonical(quant["name"]) != "up_input"
                    or quant["scalars"] != [5120, 7 if layer == 40 else 8]
                    or canonical(power["name"]) != "plane_rms"
                    or power["scalars"] != [16]
                    or power["tensors"] != [series[5]["tensors"][0], series[6]["tensors"][1]]
                    or len(quant["tensors"]) != 3
                    or quant["tensors"][1:] != series[0]["tensors"][:2]
                    or series[4]["tensors"][-1] != series[7]["tensors"][0]
                    or series[4]["tensors"][0] != series[2]["tensors"][-1]
                    or series[4]["tensors"][1] != series[3]["tensors"][-1]
                ):
                    raise ValueError(f"unexpected external quantization at {layer}")
                keep[quant["t"]] = layer * OPS + 1
                selected.append(quant["t"])
            if layer in (41, 42):
                prior = step[all_ends[layer - 1]]["tensors"]
                if (
                    series[0]["tensors"][:2] != prior[7:9]
                    or series[6]["tensors"][0] != prior[6]
                    or series[4]["tensors"][5] != series[5]["tensors"][1]
                ):
                    raise ValueError(f"invalid draft layer handoff at {layer}")
            for op, item in enumerate(series, first):
                loc = item["t"]
                if keep[loc]:
                    raise ValueError("unexpected TP8 orchestration layout")
                keep[loc] = layer * OPS + op + 1
                finish[loc] = (layer - a) * 16
                selected.append(loc)
        anchor = selected[-1]
        if a == 0:
            # Move the first submission past the allocation and projection
            # that supply its Engram exchange. Retain the second exchange
            # and its dependency on the initial publication.
            projection, send, gather = step[anchor + 2 : anchor + 5]
            if (
                [t["name"] for t in (projection, send, gather)]
                != ["engram_proj", "engram_publish", "engram_allgather"]
                or len(send["tensors"]) != 3
                or len(gather["tensors"]) != 4
                or projection["tensors"][-1] != send["tensors"][0]
                or gather["tensors"][:3] != [send["tensors"][i] for i in (1, 0, 2)]
                or send["scalars"][:2] != [0, 0]
                or gather["scalars"][:3] != [0, 0, 0]
                or len(gather["scalars"]) != 5
                or send["scalars"][2:] != gather["scalars"][3:]
            ):
                raise ValueError("unexpected first Engram projection or peer window")
            keep[send["t"]] = -500
            keep[gather["t"]] = -501
            selected.extend([send["t"], gather["t"]])
            anchor = gather["t"]
        if b + 1 in INDEX_LAYERS:
            # The KV publish call follows all input allocations. The
            # two HC records are bound later during graph construction,
            # before any descriptor is copied to the device.
            anchor, front = _index_prologue(step, all_ends, b + 1)
            if b + 1 in (24, 28, 32, 36):
                front = list(front)
                projection, output = _index_weights(step, anchor, all_ends[b + 1], front[0][1])
                keep[projection] = -200 - (b + 1)
                keep[output] = -300 - (b + 1)
                selected.extend((projection, output))
            for op, task in front:
                loc = task["t"]
                if keep[loc]:
                    raise ValueError(f"overlapping index prologue at layer {b + 1}")
                keep[loc] = (b + 1) * OPS + op + 1
                selected.append(loc)
                finish[loc] = (b - a) * 16
        finish[anchor] += b - a + 1
        boundaries[anchor] = selected
        for i in selected:
            contraction[i] = anchor
    fans = [[] for _ in range(n)]
    for i, selected in boundaries.items():
        external = {contraction.get(d, d) for j in selected for d in step[j]["deps"] if d not in selected}
        fans[i] = sorted(d + 1 for d in external)
    for i, t in enumerate(step):
        if i not in contraction:
            fans[i] = sorted({contraction[d] + 1 for d in t["deps"] if d in contraction})
            if fans[i] and t["name"] == "-":
                raise ValueError("an allocation cannot wait on a contracted task")
        if any(d > i for d in fans[i]) or len(fans[i]) >= 128:
            raise ValueError("unexpected TP8 orchestration layout")
    # Both row selectors follow the same C1A score kernel. With 16
    # rows including padding, neither task needs all 64 Vector lanes.
    # Negative finish entries are block counts for unfused tasks.
    (pool,) = [r["t"] for r in step if canonical(r["name"]) == "deepseek_select_pool"]
    left, right = step[pool - 1 : pool + 1]
    if (
        canonical(left["name"]) != "deepseek_select"
        or left["scalars"] != [1, 8, 0, 128]
        or right["scalars"] != [3, 8, 1, 128]
        or left["tensors"][1] != right["tensors"][1]
        or left["tensors"][5] in right["tensors"][4:]
        or any(r["blocks"] != 64 or len(r["tensors"]) != 6 or r["t"] in contraction for r in (left, right))
    ):
        raise ValueError("unexpected C1A selector layout")
    finish[pool - 1] = finish[pool] = -16
    return keep, finish, fans, contraction


# Reserve one ordinary INOUT for chain scratch and up to seven for
# outputs shared with standalone PyPTO tasks.
CHAIN_ARGS = 8


def _storage(step, owners, signatures):
    """Express the layer table with the current run's HBG tensor handles.

    Some views are evaluated after the submission that consumes them.
    The allocation itself is always available at submission. Register its
    base once per reader and keep the view's own byte offset in the table.
    """
    roots = {}
    sizes = {}
    independent = set()
    readers = {k: set() for k in sorted(set(owners.values()))}
    writers = {k: set() for k in readers}
    fields = []
    for row in step:
        key = row["t"]
        views = [v[0] for v in row["tensors"]]
        if row["kind"] == 1:
            for v, size in zip(views, row["sizes"], strict=True):
                roots[v] = len(roots)
                sizes[v] = size
        if key not in owners:
            if row["kind"] != 1:
                independent.update(v for v in views if v in roots)
            fields.append([])
            continue
        target = owners[key]
        directions = signatures[row["name"].split("+")[0]]
        for v, direction in zip(views, directions, strict=True):
            if v in roots:
                readers[target].add(v)
                if direction != "IN":
                    writers[target].add(v)
        fields.append([roots.get(v, -1) for v in views])

    shared = independent.intersection(set().union(*readers.values()))
    # Slot zero is a complete external address. Slot one holds the
    # workspace. Others are ordinary HBG allocations shared across tasks.
    slots = {v: i + 2 for i, v in enumerate(sorted(shared))}
    scratch = 0
    locations = []
    for v in roots:
        if v in independent:
            locations.append((slots.get(v, 0), 0))
        else:
            locations.append((1, scratch))
            scratch += (sizes[v] + 1023) & ~1023
    if not 0 < scratch < 2**32:
        raise ValueError("invalid layer workspace size")

    reads, writes = [], []
    for target, used in readers.items():
        reads.append([roots[v] for v in sorted(shared & used)])
        output = [roots[v] for v in sorted(shared & writers[target])]
        if not 1 <= len(output) < CHAIN_ARGS:
            raise ValueError("unexpected number of shared layer outputs")
        writes.append(output + [-1] * (CHAIN_ARGS - 1 - len(output)))
    return locations, scratch, fields, reads, writes


def fuse(code, fid, mail_index, layout, graph, signatures):
    """Replace only the task submissions inside the emitted entry."""
    keep, finish, fans, _ = layout
    n = len(keep)
    code, c = re.subn(r"(expected_arg_count = )(\d+)", lambda m: m[1] + str(int(m[2]) + 2), code)
    if c != 1:
        raise ValueError("unexpected TP8 orchestration layout")

    def numbers(a):
        return ",".join(map(str, a))

    def table(rows):
        return ",\n".join("{" + numbers(row) + "}" for row in rows)

    locations, size, fields, reads, writes = _storage(graph[:n], layout[3], signatures)
    width = max(map(len, reads)) + 1
    keys = dict(
        LOCATIONS=table(locations),
        SCRATCH=size,
        FIELDS=table(fields),
        READS=table([r + [-1] * (width - len(r)) for r in reads]),
        WIDTH=width,
        WRITES=table(writes),
        OUTPUTS=CHAIN_ARGS - 1,
        PACKETS=len(reads),
        DEVICE_INDEX=mail_index + 1,
        HOST_INDEX=mail_index + 2,
        TOTAL=n,
        PICKS=numbers(keep),
        FINISH=numbers(finish),
        FANIN=max(map(len, fans)),
        CUBE=fid,
        VECTOR=fid + 1,
        WINDOW_CUBE=fid + 2,
        WINDOW_VECTOR=fid + 3,
        DRAFT_CUBE=fid + 4,
        DRAFT_VECTOR=fid + 5,
        FANS=table(fans),
    )
    snippet = (HOST / "reuse_orch.inc").read_text()
    for k, v in keys.items():
        if "@" + k + "@" not in snippet:
            raise ValueError("unexpected TP8 orchestration layout")
        snippet = snippet.replace("@" + k + "@", str(v))
    header = (HOST / "reuse_layout.hpp").read_text().replace("#pragma once", "")
    lead = "    // External tensors"
    start = code.index(lead)
    # Keep the tokens in the original host calls. Only replace the
    # submission functions, after all branches and tensor views are formed.
    tail = code[start:]
    replacements = [
        ("rt_submit_aiv_task", "launch_aiv"),
        ("rt_submit_aic_task", "launch_aic"),
        ("rt_submit_dummy_task", "dummy"),
        ("rt_submit_task", "launch"),
        ("alloc_tensors", "allocate"),
    ]
    for src, dst in replacements:
        if src + "(" not in tail:
            raise ValueError("unexpected TP8 orchestration layout")
        tail = tail.replace(src + "(", dst + "(")
    stop = '    }\n}\n\n}  // extern "C"'
    if tail.count(stop) != 1:
        raise ValueError("unexpected TP8 orchestration layout")
    tail = tail.replace(
        stop,
        f"""    checked(offset=={n});
    checked(group=={len(reads)} && next_root==nroots);
    host_words[seq]=q8frame::Magic;
"""
        + stop,
    )
    body = code[:start].replace("    TaskId prior_step=", "    Tensor scratch;\n    TaskId prior_step=")
    return header + body + snippet + "\n" + tail


def check_dependencies(before, after, layout):
    """Reject any contraction that loses an ordering edge or step gate."""
    keep, finish, _, owners = layout
    index = {}
    j = 0
    base = len(keep)
    if len(before) != base * STEPS:
        raise ValueError("unexpected task count")
    if len(after[0]["tensors"]) != len(before[0]["tensors"]) + 1:
        raise ValueError("expected one workspace backing the layer table")
    after = [{**after[0], "tensors": after[0]["tensors"][:-1]}, *after[1:]]
    for row in before:
        local = row["t"] % base
        index[row["t"]] = j
        if local in owners:
            if owners[local] != local:
                continue
            first = after[j]["scalars"][2]
            group = "reuse_stack_0" if first < 2 else "reuse_stack_40" if first == 40 else "reuse_stack"
            if after[j]["name"] != f"{group}_aic+{group}_aiv" or after[j]["blocks"] != 32:
                raise ValueError("expected a 32-cluster mixed chain")
        elif after[j]["blocks"] != (-finish[local] if finish[local] < 0 else row["blocks"]) or any(
            row[k] != after[j][k] for k in ("kind", "name", "tensors", "scalars")
        ):
            raise ValueError(f"changed unfused operation {row['name']}")
        j += 1
    if j != len(after):
        raise ValueError("unmapped HBG tasks")
    # Task rows inside a chain can be interleaved with allocations.
    # Map every member to the actual terminal submission.
    for step in range(STEPS):
        for local, end in owners.items():
            index[step * base + local] = index[step * base + end]

    # Preserve reachability of every old data and control edge, including
    # the independent DSpark captures and the eight receipt boundaries.
    coverage = []
    for j, t in enumerate(after):
        mask = 1 << j
        for k in t["deps"]:
            mask |= coverage[k]
        coverage.append(mask)
    for t in before:
        j = index[t["t"]]
        for d in t["deps"]:
            if not ((coverage[j] >> index[d]) & 1):
                raise ValueError(f"lost dependency from task {d} to {t['t']} in the layer chain")
