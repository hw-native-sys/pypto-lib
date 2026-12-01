# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Lower model-local native operations in generated distributed sources."""

from contextlib import contextmanager
from hashlib import sha256
import importlib
import json
from pathlib import Path
import re

if __name__ == "__main__" and not __package__:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "models.deepseek_v4_flash_lowlat"

from . import mk1_source, mk2_source, native_source, wave_f_source
from .native_kernels import echo_sources
from .multicycle_source import PROFILES
from .resident_layouts import PREFILL_EXPERT_LAYOUT_MARKER, TARGET_EXPERT_LAYOUT


def _unique(pattern, text, label):
    matches = tuple(re.finditer(pattern, text))
    if len(matches) != 1:
        raise ValueError(f"Expected one generated {label}, got {len(matches)}")
    return matches[0]


def _replace(text, old, new, label):
    if text.count(old) != 1:
        raise ValueError(f"Expected one generated {label}")
    return text.replace(old, new, 1)


_PACKED_EXPERT_VIEW = '''
static Tensor lowlat_packed_expert(Tensor view, const Tensor* const* roots, uint32_t layer, uint32_t matrix) {
    if (layer >= 42) return view;
    const Tensor& bank = *roots[layer % 3];
    const uint64_t matrix_index = 3ULL * (layer / 3) * 257 + matrix;
    view.buffer = bank.buffer;
    view.start_offset = bank.start_offset + matrix_index * 1024 * 1024;
    return view;
}
'''


def _selectors(config):
    pattern = r'(?m)^\s*\{"func_id": (\d+), "name": "([^"]+)".*"signature": \[([^\n]*)\]\},$'
    table = {}
    for fid, name, modes in re.findall(pattern, config):
        if name in table:
            raise ValueError(f"Duplicate generated native kernel {name}")
        table[name] = int(fid), tuple(re.findall(r'_D\.(\w+)', modes))
    return table


def _directions(config, name, old, new):
    field = lambda values: ", ".join(f"_D.{mode}" for mode in values)
    row = _unique(rf'(?m)^.*"name": "{re.escape(name)}".*$', config, name)
    before = row[0]
    after = _replace(before, f'"signature": [{field(old)}]', f'"signature": [{field(new)}]', name)
    return config[:row.start()] + after + config[row.end():]


def _args(source, name, mode):
    return re.findall(rf"\b{re.escape(name)}\.add_{mode}\((.*)\);", source)


def _reserve_fids(config, chip, reserved):
    """Move compiler-assigned FIDs that collide with the native registry."""
    selectors = _selectors(config)
    occupied = {fid for fid, _ in selectors.values()}
    first = max(occupied | set(reserved)) + 1
    replacements = {old: first + index for index, old in enumerate(sorted(occupied & set(reserved)))}
    if not replacements:
        return config, chip

    def new_fid(match):
        return f"{match[1]}{replacements.get(int(match[2]), int(match[2]))}"

    config = re.sub(r'("func_id": )(\d+)', new_fid, config)
    chip = re.sub(r"(rt_submit_ai[cv]_task\(\s*)(\d+)(?=\s*,)", new_fid, chip)

    def remap_mix(match):
        return match[1] + re.sub(r"\d+", lambda fid: str(replacements.get(int(fid[0]), int(fid[0]))), match[2])

    chip = re.sub(r"(MixedKernels\s+\w+\s*=\s*\{)([\d,\s]+)(?=\})", remap_mix, chip)
    return config, chip


def _register(config, entries):
    marker = _unique(r"(?m)^KERNELS = \[\n", config, "kernel registry")
    lines = []
    for fid, kernel_path, directions in entries:
        _, core, filename = kernel_path.split("/")
        name = filename.removesuffix(".cpp")
        signature = ", ".join(f"_D.{mode}" for mode in directions)
        lines.append(f'    {{"func_id": {fid}, "name": "{name}", '
                     f'"source": str(_ROOT_DIR / "kernels" / "{core}" / "{filename}"), '
                     f'"core_type": "{core}", "code_name": "{name}", "signature": [{signature}]}},\n')
    return config[:marker.end()] + "".join(lines) + config[marker.end():]


def _stage_args(block, label, mode):
    marker = _unique(rf"// (?:Group |Spmd [^\n]+: ){label}(?:_\d+)?\b[^\n]*\n +CoreTaskArgs (\w+);",
                     block, label)
    return _args(block, marker[1], mode)


def _reshape(block, name):
    shape = _unique(rf"(?m)^\s*Tensor {name} = \w+\.reshape\((\w+), 2\);$", block, name)
    declaration = _unique(rf"(?m)^\s*uint32_t {shape[1]}\[2\] = [^\n]+;$", block, shape[1])
    return declaration[0].strip(), shape[0].strip()


def _exchange_scalars(scalars, banked):
    """Read the rank row, optional bank geometry and transport contexts in ABI order."""
    if len(scalars) != (6 if banked else 3):
        raise ValueError(f"Unexpected fused exchange scalars: {scalars}")
    row, *geometry, window_context, signal_context = scalars
    return row, tuple(geometry), (window_context, signal_context)


def _exchange_definitions(body, names):
    declarations = [
        _unique(rf"(?m)^ +(int(?:32|64)_t {name} = [^;]+;)$", body, f"fused exchange {name}")
        for name in names
    ]
    return [match[1] for match in sorted(declarations, key=lambda declaration: declaration.start())]


def _mk1_operands(body, axis, bridge_ids, hca_layer):
    pre = _stage_args(body, "hc_pre_linear_rms", "input")
    norm = _stage_args(body, "hc_mix_ffn_norm", "input")
    gate = _stage_args(body, "gate_mm", "input")
    route_label = r"route_sort_and_group(?:_\d+)?"
    route = _stage_args(body, route_label, "input")
    routing = _stage_args(body, route_label, "scalar")
    expert = _stage_args(body, "exp_routed_balanced", "input")
    exchange = _call(body, r"moe_exchange_hc_fused(?:_\d+)?")
    window, signal, dst = _call_args(exchange, "inout")
    rank_row, geometry, contexts = _exchange_scalars(_call_args(exchange, "scalar"), axis in (2, 3))
    bank, expected, lane_base = geometry or ("0", "8", "0")
    active = re.search(r"int64_t active_tokens_inline\d+ = static_cast<int64_t>\((\w+)\);", body)
    if (len(pre), len(norm), len(gate), len(expert)) != (2, 6, 2, 12) or active is None:
        raise ValueError(f"Unsupported generated MK1 operands at site {axis}")
    ids = route[2] if axis < 3 else bridge_ids
    layer = str(axis) if axis < 2 else routing[1] if axis == 2 else hca_layer if axis == 3 else "42"
    epoch = routing[-2] if axis in (2, 3) else "0"
    weights = (expert[4], expert[5], expert[10])
    bindings = dict(x=pre[0], hc_fn=pre[1], hc_scale=norm[2], hc_base=norm[3], gamma=norm[5],
                    gate_w=gate[1], bias="ext_s_gate_bias" if axis < 2 else route[4 if axis == 2 else 2],
                    ids=ids, hash_w=route[3] if axis < 3 else "ext_s_tid2eid",
                    w1=weights[0], w3=weights[1], w2=weights[2], w1s=expert[6], w3s=expert[7], w2s=expert[11],
                    route_signal="ext_local_moe_ready", win=window, sig=signal, dst=dst, arena="mk1_arena",
                    axis=str(axis), active="mk1_active", route_layer=layer if axis == 2 else "0",
                    rank="s_my_rank", route_epoch=epoch, my_row=rank_row,
                    route_ctx="local_moe_ready_ctx", win_ctx=contexts[0], sig_ctx=contexts[1],
                    lane_exchange=bank, expected=expected, lane_base=lane_base)
    return bindings, layer, active[1], weights, _exchange_definitions(body, (rank_row, *geometry))


def _lower_mk1(source, role):
    sites = tuple(re.finditer(r"(?m)^( +)SIMPLER_SCOPE\(\) \{\n +uint32_t post_ffn_\w+_ci_shapes", source))
    if len(sites) != 5:
        raise ValueError(f"Expected five generated MK1 sites, got {len(sites)}")
    bridge_ids = _unique(r"(?m)^ +(?:const )?Tensor&? (bridge_local_ids_inline\d+) = [^\n]+;$",
                         source, "target bridge IDs")[1]
    hca_layer = _unique(
        r"(?m)^ +(?:const )?int(?:32|64)_t (hca_layer_inline\d+) = .*;$", source, "HCA layer index",
    )[1]
    edits = []
    for axis, site in enumerate(sites):
        indent = site[1]
        end = re.search(rf"(?m)^{indent}\}}\n", source[site.end():])
        if end is None:
            raise ValueError(f"MK1 scope {axis} is not closed")
        stop = end.end() + site.end()
        body = source[site.start():stop]
        if len(re.findall(r"rt_submit_(?:ai[cv]_)?task\(", body)) != 8:
            raise ValueError(f"Unsupported generated MK1 task sequence at site {axis}")
        args, layer, active, weights, exchange_defs = _mk1_operands(body, axis, bridge_ids, hca_layer)
        dims, = (arg for arg in _stage_args(body, "hc_pre_linear_rms", "scalar") if arg.startswith("t_dim_"))
        dim_decl = _unique(rf"(?m)^ +(int64_t {dims} = 6;)$", body, "MK1 six-row extent")
        lines = [dim_decl[1]]
        for name in (args["x"], args["gamma"], *weights, args["dst"]):
            lines.extend(_reshape(body, name))
        for matrix, (field, weight) in enumerate(zip(("w1", "w3", "w2"), weights, strict=True)):
            lines.append(f"const Tensor mk1_{field} = lowlat_packed_expert({weight}, mk1_weights, {layer}, {matrix});")
            args[field] = f"mk1_{field}"
        lines.extend(exchange_defs)
        lines.append(f"const int32_t mk1_active = std::clamp<int64_t>({active}, 0, 6);")
        if role in mk1_source.ECHO_ROLES:
            args[mk1_source.ECHO_SCALAR] = (
                f"lowlat::request_carry::next_route(echo_arena, echo_carry, native_cycle, native_cycles, {layer})"
            )
        launch = mk1_source.emit_mk1_submission(role, args)
        lines.extend(launch.splitlines())
        rendered = "".join(indent + "    " + line + "\n" for line in lines)
        edits.append((site.start(), stop, f"{indent}SIMPLER_SCOPE() {{\n{rendered}{indent}}}\n"))
    for start, stop, value in reversed(edits):
        source = source[:start] + value + source[stop:]

    arena = f"""
    const uint32_t mk1_arena_shape[] = {{{mk1_source.ARENA_BYTES}}};
    TensorCreateInfo mk1_arena_info(mk1_arena_shape, 1, DataType::INT8, /*manual_dep=*/true);
    TaskOutputTensors mk1_alloc = alloc_tensors(mk1_arena_info);
    const Tensor& mk1_arena = mk1_alloc.get_ref(0);
    const Tensor* mk1_weights[] = {{&ext_s_routed_w1, &ext_s_routed_w3, &ext_s_routed_w2}};
    for (uint32_t credit = 0; credit < {mk1_source.CREDIT_COUNT}; ++credit) {{
        for (uint32_t byte = 0; byte < 4; ++byte) {{
            const uint32_t index[] = {{{mk1_source.CREDIT_BASE} + credit * {mk1_source.CREDIT_STRIDE_BYTES} + byte}};
            set_tensor_data(mk1_arena, 1, index, int8_t{{0}});
        }}
    }}
"""
    loop = _unique(r"(?m)^    for \(int64_t native_cycle = 0;", source, "native parent loop")
    source = source[:loop.start()] + arena + source[loop.start():]
    return _replace(source, '#include "tensor.h"\n',
                    '#include "tensor.h"\n' + _PACKED_EXPERT_VIEW, "chip headers")


def _static_attention(selectors, chip):
    """Retain the generated launch sites and replace the six NZ readers."""
    sources = mk2_source.static_attention_sources(mk2_source.STATIC_ATTENTION_LAYOUT)
    for path in sources:
        name = path.rsplit("/", 1)[1].removesuffix(".cpp")
        fid, modes = selectors[name]
        expected = ("IN", "IN", "INOUT") if name.startswith("proj_") else ("INOUT", "IN", "IN")
        if modes != expected or not re.search(rf"\brt_submit_aic_task\({fid},", chip):
            raise ValueError(f"The generated {name} launch does not match its NZ reader")
    return sources


_C4_FIDS = (227, 228, 229)


def _call(text, label, start=0):
    """Locate a generated task descriptor and the submission that consumes it."""
    begin = re.search(rf"(?m)^( +)// (?:Group |(?:Spmd [^\n]+|Task \d+): ){label}\b[^\n]*\n"
                      r" +CoreTaskArgs (\w+);", text[start:])
    if begin is None:
        raise ValueError(f"Missing generated {label} call")
    bounds = start + begin.start(), start + begin.end()
    submit = re.search(rf"(?m)^\s*TaskOutputTensors (\w+) = "
                       rf"rt_submit_(?:ai[cv]_)?task\((\w+), {begin[2]}\);\n", text[bounds[1]:])
    if submit is None:
        raise ValueError(f"Missing generated submission for {label}")
    end = submit.end() + bounds[1]
    return bounds[0], end, begin[1], begin[2], submit[1], text[bounds[0]:end]


def _lower_c4(source):
    """Fuse rank-owned score, leaf selection and descriptor publication."""
    score_sites = tuple(re.finditer(r"(?m)^ +// Group score: MixedKernels", source))
    if len(score_sites) != 2:
        raise ValueError(f"Expected two rank-owned C4 sites, got {len(score_sites)}")
    edits = []
    for ordinal, site in enumerate(score_sites):
        score = _call(source, "score", site.start())
        topk = _call(source, r"topk_leaf(?:_\d+)?", score[1])
        plan = _call(source, r"c4_exchange_plan_fused(?:_\d+)?", topk[1])

        leaf, = _call_args(topk, "inout")
        leaf_view, positions, swa = _call_args(plan, "input")
        owned, ready, sorted_ids, bias, descriptors = _call_args(plan, "inout")
        _unique(rf"(?m)^ +{leaf_view} = {leaf};$", source[topk[1]:plan[0]].split("} else {")[0],
                "C4 leaf backing")
        plan_scalars = _call_args(plan, "scalar")
        if ordinal == 0:
            rank, _, epoch, owned_ctx, ready_ctx = plan_scalars
        else:
            rank, owned_ctx, ready_ctx = plan_scalars
            epoch = None
        upstream = _unique(rf"{plan[3]}_deps\[{plan[3]}_deps_count\+\+\] = (\w+);",
                           plan[5], "C4 score predecessor")[1]
        old_args = re.findall(rf"{score[3]}\.add_(input|inout)\((\w+)\);", score[5])
        score_buffer, = (arg for arg in old_args if arg[0] == "inout" and arg[1].startswith("score_flat"))
        old_args.remove(score_buffer)
        # The generated strided loop lists its carried output before its inputs.
        # The native score entry consumes that output after the three leading inputs.
        old_args.insert(3, score_buffer)
        if len(old_args) != 10 or old_args[1] != ("input", positions):
            raise ValueError(f"Generated score slot order differs at C4 site {ordinal}")
        tensor_args = [*old_args, ("inout", leaf), ("inout", owned), ("inout", ready),
                       ("inout", sorted_ids), ("input", swa), ("inout", bias), ("inout", descriptors)]
        branch = tuple(re.finditer(r"(?m)^( +)if \(\(static_cast<int64_t>\(s_my_rank\) < 6\)\) \{\n",
                                   source[:score[0]]))
        if not branch or branch[-1][1] != score[2][:-4]:
            raise ValueError(f"Unsupported rank-owner branch at C4 site {ordinal}")
        owner = f"c4_owner_{ordinal}"
        row = f"c4_lane_{ordinal}"
        prefix = branch[-1].start()
        edits.append((prefix, prefix, f"{branch[-1][1]}TaskId {owner} = TaskId::invalid();\n"))
        args = f"c4_args_{ordinal}"
        lines = [f"CoreTaskArgs {args};"]
        lines.extend(f"{args}.add_{mode}({value});" for mode, value in tensor_args)
        scalars = [rank]
        if ordinal == 0:
            lines.append(f"const int64_t {row} = ((static_cast<int64_t>({epoch}) - 1) % 2) * 6;")
            scalars.extend((row, epoch))
        scalars.extend((owned_ctx, ready_ctx))
        lines.extend(f"{args}.add_scalar({value});" for value in scalars)
        cube = _C4_FIDS[0]
        vec = _C4_FIDS[ordinal + 1]
        blocks = f"c4_blocks_{ordinal}"
        lines.extend((f"const int {blocks} = std::min<int>(24, rt_available_cluster_count());",
                      f"if ({blocks} < 4) throw std::runtime_error(\"Native CSA requires at least four mixed clusters\");",
                      f"{args}.launch_spec.set_block_num({blocks});",
                      f"{args}.launch_spec.set_require_sync_start(true);",
                      f"{args}.set_allow_early_resolve(true);",
                      f"if ({upstream}.is_valid()) {args}.set_dependencies(&{upstream}, 1);",
                      f"MixedKernels c4_mix_{ordinal} = {{{cube}, {vec}, {vec}}};",
                      f"{owner} = rt_submit_task(c4_mix_{ordinal}, {args}).task_id();"))
        edits.append((score[0], topk[1], "".join(score[2] + line + "\n" for line in lines)))

        planned = _unique(rf"(?m)^ +TaskId (\w+) = {plan[4]}\.task_id\(\);\n",
                          source[plan[1]:], "C4 descriptor completion")
        indent = plan[2]
        fallback = f"{indent}TaskId {planned[1]} = {owner};\n{indent}if (s_my_rank >= 6) {{\n"
        fallback += "".join("    " + line if line.strip() else line for line in plan[5].splitlines(keepends=True))
        fallback += f"{indent}    {planned[1]} = {plan[4]}.task_id();\n{indent}}}\n"
        edits.append((plan[0], plan[1] + planned.end(), fallback))
    for start, stop, insertion in sorted(edits, reverse=True):
        source = source[:start] + insertion + source[stop:]
    return source


_MK2_FIDS = tuple(range(232, 242))
# Registry access is per core. MIX launch access is the union in AttentionTail.
_MK2_INOUT = (
    (5, 6, 7, 8, 13, 15, 16, 17, 19, 20, 21, 25),
    (5, 6, 7, 8, 13, 15, 16, 17, 19, 20, 21, 25),
    (5, 6, 7, 8, 13, 15, 16, 17, 19, 20, 21, 25),
    (5, 6, 7, 8, 13, 15, 16, 17, 19, 20, 21, 25),
    (0, 1, 2, 12, 17, 19, 20, 21, 23, 24, 25, 29),
    (0, 1, 2, 12, 17, 19, 20, 21, 23, 24, 25, 29),
    (1, 2, 3, 11, 16, 18, 19, 20, 22, 23, 24, 28),
    (1, 2, 3, 11, 16, 18, 19, 20, 22, 23, 24, 28),
    (0, 1, 2, 12, 17, 19, 20, 21, 23, 24, 25, 29),
    (0, 1, 2, 12, 17, 19, 20, 21, 23, 24, 25, 29),
)
_ECHO_REGISTRY = {
    "packed_spec_norm": (244, ("IN",) * 6 + ("INOUT",) * 4),
    "packed_spec_top6": (245, ("IN",) * 3 + ("INOUT",)),
    "compact_roster": (246, ("IN", "IN", "INOUT")),
    "marked_prefetch_attn_w": (247, ("IN",) * 6 + ("INOUT",)),
    "marked_prefetch_attn_w_1": (248, ("IN",) * 12 + ("INOUT",)),
}
_MK2_QK_SLOTS = (
    ("swa_indices", "swa_lens", "window_kv", "q", "swa_bias", "partial_li", "partial_mi", "partial_oi", "qk_pipe"),
    ("swa_indices", "swa_lens", "window_kv", "q", "swa_bias", "partial_li", "partial_mi", "partial_oi", "qk_pipe"),
    ("partial_li", "partial_mi", "partial_oi", "descriptors", "sparse_bias", "positions",
     "swa_indices", "window_kv", "compressed_indices", "compressed_page_table", "compressed_kv", "q", "qk_pipe"),
    ("compressed_lens", "partial_li", "partial_mi", "partial_oi", "swa_lens", "swa_indices",
     "window_kv", "page_runs", "compressed_kv", "compressed_page_table", "q", "qk_pipe"),
    ("partial_li", "partial_mi", "partial_oi", "descriptors", "sparse_bias", "positions",
     "swa_indices", "window_kv", "compressed_indices", "compressed_page_table", "compressed_kv", "q", "qk_pipe"),
)


def _call_args(call, mode):
    return _args(call[5], call[3], mode)


def _render_tensor_batch(indent, allocation, entries):
    if not entries:
        return ""
    arguments = ", ".join(info for info, _ in entries)
    lines = [f"TaskOutputTensors {allocation} = alloc_tensors({arguments});"]
    lines.extend(f"const Tensor& {tensor} = {allocation}.get_ref({index});"
                 for index, (_, tensor) in enumerate(entries))
    return "".join(indent + line + "\n" for line in lines)


def _tensor_batch(source, tensor):
    """Find a generated allocation together with its ordered tensor bindings."""
    allocation = _unique(
        rf"(?m)^( +)TaskOutputTensors (\w+) = alloc_tensors\(((?:\w+, )*{tensor}_ci(?:, \w+)*)\);\n",
        source, f"{tensor} allocation",
    )
    indent, name, arguments = allocation.groups()
    entries = [(info, info.removesuffix("_ci")) for info in arguments.split(", ")]
    expected = _render_tensor_batch(indent, name, entries)
    if not source.startswith(expected, allocation.start()):
        raise ValueError(f"Unexpected generated output bindings for {tensor}")
    return allocation.start(), allocation.start() + len(expected), indent, name, entries


def _place_mk2_qk_scratch(source, ordinal, anchor, definitions, scratch):
    """Insert the full-width QK buffers after their owning allocation anchor."""
    first, last, indent, allocation, entries = _tensor_batch(source, anchor)
    split = next(i for i, (_, tensor) in enumerate(entries) if tensor == anchor) + 1
    entries[split:split] = scratch
    # Keep the generated batches within the compiler's 16-output packing width.
    code = "".join(indent + line + "\n" for line in definitions)
    code += _render_tensor_batch(indent, allocation, entries[:16])
    code += _render_tensor_batch(indent, f"lowlat_qk_tail_{ordinal}", entries[16:])
    return source[:first] + code + source[last:]


def _mk2_attention_inputs(source, ordinal, loop, loop_end, qk, merge, packed):
    """Recover full-width operand views from one compiler-generated cohort loop."""
    names = _MK2_QK_SLOTS[ordinal]
    raw_args = re.findall(rf"{qk[3]}\.add_(?:input|inout)\((\w+)\);", qk[5])
    bindings = dict(zip(names, raw_args, strict=True))
    merge_inputs = _call_args(merge, "input")
    if merge_inputs[:3] != [bindings[x] for x in ("partial_mi", "partial_li", "partial_oi")]:
        raise ValueError(f"MK2 site {ordinal} merge does not own the generated QK partials")
    rope = ("sink", "rope_swap", "rope_cos", "rope_sin") if ordinal < 2 else (
        "sink", "rope_cos", "rope_sin", "rope_swap",
    )
    bindings.update(zip(rope, merge_inputs[4:] if ordinal == 3 else merge_inputs[3:], strict=True))
    if ordinal == 3 and merge_inputs[3] != bindings["compressed_lens"]:
        raise ValueError("HCA merge and QK use different sequence lengths")
    qk_scalars = _call_args(qk, "scalar")
    if len(qk_scalars) != (3 if ordinal == 3 else 2) or loop[2] not in source[loop.end():qk[0]]:
        raise ValueError(f"Unsupported generated MK2 cohort geometry at site {ordinal}")
    bindings["head_base"] = qk_scalars[-1]
    bindings["group"] = "s_my_rank"
    if ordinal == 3:
        bindings["compressed_blocks"] = qk_scalars[0]
    upstream = re.findall(r"_deps\[\w+_deps_count\+\+\] = (\w+);", qk[5])
    if len(upstream) != int(ordinal in (2, 4)):
        raise ValueError(f"MK2 site {ordinal} has unexpected predecessor dependencies")

    views = source[loop.end():qk[0]]
    partial_names = [bindings[name] for name in ("partial_mi", "partial_li", "partial_oi")]
    fifo = bindings["qk_pipe"]
    width = _unique(rf"{partial_names[0]}_ci_shapes\[2\] = \{{(\d+), 1\}}", views, "cohort rows")
    rows = 2 * int(width[1])
    fifo_size = _unique(rf"{fifo}_ci_shapes\[1\] = \{{static_cast<uint32_t>\(\((\d+)\) \* \((\d+)\)\)\}}",
                        views, "cohort FIFO")
    block_num = 3 if ordinal < 2 else 12
    if int(fifo_size[2]) != block_num:
        raise ValueError(f"Wrong MK2 cohort block count at site {ordinal}")
    indent = loop[1]
    anchor = packed if ordinal < 2 else bindings["page_runs" if ordinal == 3 else "descriptors"]
    _, anchor_end, anchor_indent, _, _ = _tensor_batch(source, anchor)
    between = source[anchor_end:loop.start()]
    exit_scope = rf"(?m)^ {{0,{len(indent) - 1}}}\}}"
    if anchor_end > loop.start() or anchor_indent != indent or re.search(exit_scope, between):
        raise ValueError(f"MK2 site {ordinal} allocation and cohort are not in the same scope")

    rshape, vshape, fshape = (f"lowlat_{name}_{ordinal}" for name in ("partial_rows", "partial_values", "qk_fifo"))
    rinfo, vinfo, finfo = (f"lowlat_{name}_{ordinal}" for name in ("partial_info", "values_info", "qk_info"))
    definitions = [
        f"const uint32_t {rshape}[] = {{{rows}, 1}};",
        f"const uint32_t {vshape}[] = {{{rows}, 512}};",
        f"const uint32_t {fshape}[] = {{{2 * int(fifo_size[1]) * block_num}}};",
        f"TensorCreateInfo {rinfo}({rshape}, 2, DataType::FLOAT32);",
        f"TensorCreateInfo {vinfo}({vshape}, 2, DataType::FLOAT32);",
        f"TensorCreateInfo {finfo}({fshape}, 1, DataType::FLOAT32, /*manual_dep=*/true);",
    ]
    scratch = list(zip((rinfo, rinfo, vinfo, finfo), (*partial_names, fifo), strict=True))
    code = []
    for name, value in bindings.items():
        if name not in ("head_base", "group", "compressed_blocks"):
            code.append(f"mk2_{name} = {value};")
    for name in ("head_base", "group", "compressed_blocks"):
        if name in bindings:
            code.append(f"mk2_{name} = static_cast<uint64_t>({bindings[name]});")
    predecessor = upstream[0] if upstream else "TaskId::invalid()"
    code.extend((f"mk2_upstream = {predecessor};", "mk2_pending = true;"))
    replacement = loop.start(), loop_end, "".join(indent + line + "\n" for line in code)
    return replacement, bindings.keys(), (ordinal, anchor, definitions, scratch)


def _mk2_projection_inputs(source, cursor):
    pad = _call(source, r"quant_pad_zero(?:_\d+)?", cursor)
    a = _call(source, r"proj_a_mm(?:_\d+)?", pad[1])
    quant = _call(source, r"quant(?:_\d+)?", a[1])
    b = _call(source, r"proj_b_mm(?:_\d+)?", quant[1])
    dequant = _call(source, r"oproj_dequant(?:_\d+)?", b[1])
    exchange = _call(source, r"oproj_exchange_hc_fused(?:_\d+)?", dequant[1])
    packed, wo_a = _call_args(a, "input")
    proj_a, = _call_args(a, "inout")
    base, = _call_args(a, "scalar")
    activation, _ = _call_args(quant, "inout")
    proj_a_i8, = _call_args(pad, "inout")
    _, wo_b = _call_args(b, "input")
    proj_b, = _call_args(b, "inout")
    _, _, wo_b_scale = _call_args(dequant, "input")
    window, signal, output = _call_args(exchange, "inout")
    partial, post, comb, residual = _call_args(exchange, "input")
    if _call_args(dequant, "inout") != [partial]:
        raise ValueError("The fused projection exchange must consume its dequantized partial")
    first, last, indent, allocation, entries = _tensor_batch(source, partial)
    if last > pad[0] or len(re.findall(rf"\b{partial}\b", source)) != 3:
        raise ValueError("The fallback projection partial has unexpected uses")
    remaining = [entry for entry in entries if entry[1] != partial]
    eager = first, last, _render_tensor_batch(indent, allocation, remaining)
    tensors = dict(packed_attention=packed, wo_a=wo_a, proj_a=proj_a, proj_a_i8=proj_a_i8,
                   activation_scale=activation, wo_b=wo_b, proj_b_i32=proj_b,
                   reduce_window=window, reduce_signal=signal, hc_post=post,
                   hc_comb=comb, hc_src=residual, hc_dst=output, wo_b_scale=wo_b_scale)
    capture = dict(tensors)
    for name in ("hc_post", "hc_comb", "hc_src", "hc_dst"):
        del capture[name]
    stop = _unique(r"(?m)^ +group_done_\w+\[0\] = \w+;\n",
                   source[dequant[1]:exchange[0]], "projection exit")
    end = dequant[1] + stop.end()
    scope_indent = exchange[2]
    scopes = tuple(re.finditer(rf"(?m)^{scope_indent}SIMPLER_SCOPE\(ScopeMode::MANUAL\) \{{\n",
                               source[cursor:pad[0]]))
    if not scopes or pad[2] != scope_indent + "    ":
        raise ValueError("The projection fallback must share its outer scope with the exchange")
    scope = cursor + scopes[-1].start()
    close = re.search(rf"(?m)^{scope_indent}}}\n", source[scope:exchange[0]])
    if close is None or scope + close.start() < end:
        raise ValueError("The projection fallback scope closes before dequantization")
    # Allocate in the exchange's runtime scope so the backing survives the
    # nested manual scope that submits projection and dequantization.
    fallback = (
        f"{scope_indent}Tensor {partial} = ext_d_main_proj_weight;\n"
        f"{scope_indent}if (!mk2_pending) {{\n"
        f"{scope_indent}    auto lowlat_part_f32 = alloc_tensors({partial}_ci);\n"
        f"{scope_indent}    {partial} = lowlat_part_f32.get_ref(0);\n"
        f"{scope_indent}}}\n"
    )
    captures = "".join(pad[2] + "    " + f"mk2_{name} = {value};\n" for name, value in capture.items())
    captures += f"{pad[2]}    mk2_row_base = {base};\n"
    old = source[pad[0]:end]
    replacement = f"{pad[2]}if (mk2_pending) {{\n{captures}{pad[2]}}} else {{\n"
    replacement += "".join("    " + line if line.strip() else line for line in old.splitlines(keepends=True))
    replacement += f"{pad[2]}}}\n"
    return [eager, (scope, scope, fallback), (pad[0], end, replacement)], exchange, tensors


def _mk2_launch(ordinal, tail, exchange, tensors, attention_inputs):
    indent = exchange[2]
    rank_row, geometry, contexts = _exchange_scalars(_call_args(exchange, "scalar"), ordinal in (2, 3))
    lines = ["CoreTaskArgs mk2_args;"]
    operands = {
        "rank_row": rank_row,
        "reduce_window_context": contexts[0],
        "reduce_signal_context": contexts[1],
    }
    if geometry:
        operands.update(zip(("exchange_bank", "exchange_expected", "exchange_base_row"), geometry, strict=True))
    operands.update({name: tensors[name] for name in ("hc_post", "hc_comb", "hc_src", "hc_dst")})
    operands["hosted_roster"] = f"hosted_table_{ordinal}"
    available = set(operands) | set(tensors) | attention_inputs | {"row_base"}
    missing = {name for name, _ in tail.slots} - available
    if missing:
        raise ValueError(f"Missing MK2 site {ordinal} operands: {sorted(missing)}")
    for name, mode in tail.slots:
        value = operands.get(name, f"mk2_{name}")
        lines.append(f"mk2_args.add_{mode}({value});")
    cube, vector = _MK2_FIDS[2 * ordinal:2 * ordinal + 2]
    lines.extend(("mk2_args.launch_spec.set_block_num(24);",
                  "mk2_args.launch_spec.set_require_sync_start(true);",
                  "mk2_args.set_allow_early_resolve(true);",
                  "if (mk2_upstream.is_valid()) mk2_args.set_dependencies(&mk2_upstream, 1);",
                  f"MixedKernels mk2_mix = {{{cube}, {vector}, {vector}}};",
                  "rt_submit_task(mk2_mix, mk2_args);",
                  "mk2_pending = false;"))
    replacement = f"{indent}if (mk2_pending) {{\n"
    replacement += "".join(indent + "    " + line + "\n" for line in lines)
    replacement += f"{indent}}} else {{\n"
    replacement += "".join("    " + line if line.strip() else line for line in exchange[5].splitlines(keepends=True))
    replacement += f"{indent}}}\n"
    return exchange[0], exchange[1], replacement


def _lower_mk2(source, role):
    """Replace the five cohort and output-projection fast paths with their MIX templates."""
    tails = mk2_source.attention_tails(role)
    begin = re.compile(r"(?m)^( +)for \(int64_t (cohort_inline\d+) = 0; \2 < 2; \2 \+= 1\) \{")
    loops = tuple(begin.finditer(source))
    if len(loops) != len(tails):
        raise ValueError(f"Expected five generated attention cohorts, got {len(loops)}")
    edits = []
    placements = []
    for ordinal, (loop, tail) in enumerate(zip(loops, tails, strict=True)):
        end = re.search(rf"(?m)^{loop[1]}\}}\n", source[loop.end():])
        if end is None:
            raise ValueError(f"Missing end of the MK2 cohort at site {ordinal}")
        end = loop.end() + end.end()
        qk = _call(source, r"qk_pv(?:_\d+)?", loop.end())
        merge = _call(source, r"merge_norm(?:_\d+)?", qk[1])
        if not (loop.end() < qk[0] < merge[0] < merge[1] < end):
            raise ValueError(f"QK and Merge are not in the same generated cohort at site {ordinal}")
        projection, exchange, tensors = _mk2_projection_inputs(source, end)
        capture, attention_inputs, placement = _mk2_attention_inputs(
            source, ordinal, loop, end, qk, merge, tensors["packed_attention"],
        )
        placements.append(placement)
        edits.append(capture)
        edits.extend(projection)
        edits.append(_mk2_launch(ordinal, tail, exchange, tensors, attention_inputs))
    for start, stop, insertion in sorted(edits, reverse=True):
        source = source[:start] + insertion + source[stop:]
    for placement in placements:
        source = _place_mk2_qk_scratch(source, *placement)
    tensor_names = {name for tail in tails for name, mode in tail.slots if mode in ("input", "inout")}
    scalar_names = {"head_base", "group", "compressed_blocks", "row_base"}
    declarations = [
        "    bool mk2_pending = false;",
        "    TaskId mk2_upstream = TaskId::invalid();",
    ]
    declarations += [f"    Tensor mk2_{name} = ext_d_main_proj_weight;" for name in sorted(tensor_names)]
    declarations += [f"    uint64_t mk2_{name} = 0;" for name in sorted(scalar_names)]
    anchor = "    const Tensor& ext_d_main_proj_weight = orch_args.tensor(0).ref();\n"
    return _replace(source, anchor, anchor + "\n".join(declarations) + "\n", "MK2 staging declarations")


def _host_view(host, name):
    return _unique(rf'(?m)^ +tensors\["(\w+)"\] = tensors\["{name}__ssa_v\d+"\]\[.+\]$',
                   host, name)[1]


def _lower_echo_host(host, chip, config):
    """Append the request-owned carry with the read-only owner-count fallback."""
    state = _host_view(host, "s_request_state")
    counts = _host_view(host, "s_num_tokens_per_owner")
    scalar = _unique(r"(?m)^( +)_ta_0\.add_scalar\(rank__idx_v\d+\)$", host, "rank scalar")
    first_tensor, _ = host[:scalar.start()].rsplit("            _ta_0 = ", 1)
    tensors = host[len(first_tensor):scalar.start()]
    count = sum(1 for _ in re.finditer(
        r"(?m)^ +(?:_ta_0\.add_tensor\(|add_chip_tensor_arg\(_ta_0,)", tensors,
    ))
    if count < 1:
        raise ValueError("Cannot locate the private ECHO carrier slot")
    binding = f'{scalar[1]}add_carry_arg(_ta_0, orch._worker, tensors["{state}"], tensors["{counts}"])\n'
    host = host[:scalar.start()] + binding + host[scalar.start():]
    host = "from models.deepseek_v4_flash_lowlat.request_state import add_carry_arg\n" + host

    arg_count = _unique(r"\.expected_arg_count = (\d+),", chip, "private orchestration arity")
    chip = chip[:arg_count.start(1)] + str(int(arg_count[1]) + 1) + chip[arg_count.end(1):]
    signature = _unique(r'(?m)^\s*"signature": \[([^\n]+)\],$', config, "orchestration signature")
    # The host adds a private communication ordinal after the registered tensors.
    ordinal = re.search(r'(?m)^ +_ta_0\.add_tensor\(make_tensor_arg\(orch\._worker, '
                        r'tensors\["__comm_d\d+_ord"\]\[[^\n]+\), TensorArgType\.INOUT\)',
                        tensors)
    if ordinal is None or len(re.findall(r"_D\.\w+", signature[1])) != count - 1:
        raise ValueError("Host carry slot disagrees with the generated chip signature")
    config = config[:signature.end(1)] + ", _D.INOUT" + config[signature.end(1):]
    loop = _unique(r"(?m)^    for \(int64_t native_cycle = 0;", chip, "ECHO parent storage")
    arena = f"""
    const Tensor& echo_carry = orch_args.tensor({count}).ref();
    const uint32_t echo_shape[] = {{static_cast<uint32_t>(native_cycles * lowlat::request_carry::kRows), 16}};
    TensorCreateInfo echo_info(echo_shape, 2, DataType::INT32);
    auto echo_allocation = alloc_tensors(echo_info);
    const Tensor& echo_arena = echo_allocation.get_ref(0);
    lowlat::request_carry::initialize_routes(echo_arena, native_cycles);
"""
    return host, chip[:loop.start()] + arena + chip[loop.start():], config


def _lower_echo_prefetch(chip):
    """Use the original attention hint sites to publish the hosted roster rows."""
    hints = tuple(re.finditer(r"(?m)^ +// Task \d+: prefetch_attn_w(?:_1)?$", chip))
    if len(hints) != 5:
        raise ValueError(f"Expected five generated attention hint sites, got {len(hints)}")
    csa = _unique(r"(?m)^ +int32_t (csa_layer_inline\d+) = .*;$", chip, "ECHO CSA layer")[1]
    hca = _unique(r"(?m)^ +int32_t (hca_layer_inline\d+) = .*;$", chip, "ECHO HCA layer")[1]
    ids = _unique(r"(?m)^ +(?:const )?Tensor&? (bridge_local_ids_inline\d+) = [^\n]+;$",
                  chip, "ECHO bridge IDs")[1]
    edits = []
    for ordinal, layer in enumerate(("0", "1", csa, hca)):
        hint = _call(chip, r"prefetch_attn_w(?:_1)?", hints[ordinal].start())
        fid, signature = _ECHO_REGISTRY["marked_prefetch_attn_w_1" if ordinal == 2 else "marked_prefetch_attn_w"]
        if len(_call_args(hint, "input")) + 1 != len(signature) or _call_args(hint, "scalar"):
            raise ValueError(f"Generated weight hint differs at ECHO site {ordinal}")
        indent = hint[2]
        table = f"hosted_table_{ordinal}"
        prelude = [
            f"const Tensor echo_weight = lowlat_packed_expert(ext_s_routed_w1, mk1_weights, {layer}, 0);",
            f"const Tensor {table} = lowlat::request_carry::prepare_slot("
            f"echo_arena, echo_carry, echo_weight, native_cycle, {layer});",
            "const uint32_t echo_view_shape[] = {1, 16};",
            "const uint32_t echo_flag_offset[] = {1, 0};",
            f"const Tensor echo_flag = {table}.view(echo_view_shape, echo_flag_offset);",
        ]
        args, block = hint[3], hint[5]
        cfg = re.search(rf"(?m)^ +{args}\.set_allow_early_resolve", block)
        if cfg is None:
            raise ValueError("Missing ECHO hint argument boundary")
        block = block[:cfg.start()] + f"{indent}{args}.add_inout(echo_flag);\n" + block[cfg.start():]
        block, changed = re.subn(rf"rt_submit_aiv_task\(\d+, {args}\);",
                                f"rt_submit_aiv_task({fid}, {args});", block)
        if changed != 1:
            raise ValueError("Missing ECHO hint submission")
        block = "".join(indent + line + "\n" for line in prelude) + block
        if ordinal < 3:
            suffix = ("l0", "l1", "csa")[ordinal]
            hashes = re.findall(rf"(?m)^ +Tensor (tid2eid_{suffix}_inline\d+) = [^\n]+;$",
                                 chip[:hint[0]])
            if not hashes:
                raise ValueError(f"Missing hash-route view at ECHO site {ordinal}")
            lines = [
                f"if ({layer} < 3) {{",
                "    const uint32_t roster_offset[] = {0, 0};",
                f"    const Tensor roster = {table}.view(echo_view_shape, roster_offset);",
                "    CoreTaskArgs compact;",
                f"    compact.add_input({hashes[-1]});",
                f"    compact.add_input({ids});",
                "    compact.add_inout(roster);",
                "    compact.add_scalar(int64_t{1});",
                "    compact.add_scalar(int64_t{10});",
                "    rt_submit_aiv_task(246, compact);",
                "}",
            ]
            block += "".join(indent + line + "\n" for line in lines)
        edits.append((hint[0], hint[1], block))
    for start, stop, value in reversed(edits):
        chip = chip[:start] + value + chip[stop:]
    return chip


def _change_width(source, fid, blocks, count):
    pattern = rf"rt_submit_aiv_task\({fid}, (\w+)\)"
    calls = re.findall(pattern, source)
    if len(calls) != count:
        raise ValueError(f"Generated call count differs for kernel {fid}: {len(calls)}")
    for name in calls:
        source, replaced = re.subn(rf"\b{name}\.launch_spec\.set_block_num\([^;]+\);",
                                  f"{name}.launch_spec.set_block_num({blocks});", source)
        if replaced != 1:
            raise ValueError(f"Generated launch width missing for {name}")
    return source


def _persistent_markov(source, selectors):
    start = _unique(r"(?m)^        TaskId (\w+__rv_v2) = (\w+);\n"
                    r"        for \(int64_t (step_inline\d+) = 0; \3 < 5; \3 \+= 1\) \{\n",
                    source, "five-step Markov loop")
    end = _unique(rf"(?m)^        TaskId \w+ = {start[1]};$", source, "Markov result")
    body = source[start.end():end.start()]
    score = _unique(r"// Group markov_shard_bias_argmax:.*\n +CoreTaskArgs (\w+);", body, "Markov score")
    exchange = _call(body, "markov_native_exchange_step")
    _, weights, logits = _args(body, score[1], "input")
    winners, fifo = _args(body, score[1], "inout")
    chunks, step, vocab_start = _args(body, score[1], "scalar")
    scored_winners, epoch, w1 = _call_args(exchange, "input")
    writes = _call_args(exchange, "inout")
    send_rows, = (name for name in writes if name.startswith("send_rows_inline"))
    pairs, arrivals, ids, embeddings = (name for name in writes if name != send_rows)
    active, _, _, exchange_step, pairs_ctx, arrivals_ctx = _call_args(exchange, "scalar")
    if scored_winners != winners or active != chunks or step != start[3] or exchange_step != step:
        raise ValueError("Generated Markov score and exchange run in different loops")
    alloc = _unique(r"(?m)^ +const Tensor& " + re.escape(fifo) + r" = .*?;\n", body, "Markov FIFO")
    allocation = "".join(line[4:] for line in body[:alloc.end()].splitlines(keepends=True))
    allocation = _drop_create_info(allocation, send_rows, 2, "8, 16", "FLOAT32")
    allocation = _replace(
        allocation, f"alloc_tensors({winners}_ci, {fifo}_ci, {send_rows}_ci);",
        f"alloc_tensors({winners}_ci, {fifo}_ci);", "Markov output batch",
    )
    cube, _ = selectors["markov_shard_bias_argmax_aic"]
    vector, _ = selectors["markov_shard_bias_argmax_aiv"]
    replacement = f"""{allocation}        const lowlat::wave_f::MarkovOperands markov_tensors{{
            {embeddings}, {weights}, {logits}, {winners}, {fifo},
            {epoch}, {pairs}, {arrivals}, {ids}, {w1},
        }};
        TaskId {start[1]} = lowlat::wave_f::submit_markov(
            {{{cube}, {vector}, {vector}}}, markov_tensors, {chunks}, {vocab_start}, s_my_rank,
            native_cycle % 2, {pairs_ctx}, {arrivals_ctx}, {start[2]});
"""
    return source[:start.start()] + replacement + source[end.start():]


def _drop_create_info(source, tensor, rank, shape, dtype):
    """Remove a compiler-generated shape and create-info declaration."""
    spec = f"{tensor}_ci"
    declaration = _unique(
        rf"(?m)^( +)uint32_t {spec}_shapes\[{rank}\] = \{{{shape}\}};\n"
        rf"\1TensorCreateInfo {spec}\({spec}_shapes, {rank}, DataType::{dtype}\);\n",
        source, f"{tensor} create info",
    )
    return source[:declaration.start()] + source[declaration.end():]


def _place_drafter_main_fifo(source):
    """Reserve the full projection FIFO beside ordered history in each cycle."""
    projection = _call(source, "dspark_main_proj")
    _, fifo = _call_args(projection, "inout")
    ordered = _unique(r"(?m)^        const Tensor& (ordered_target_hidden_inline\d+) = \w+\.get_ref\(\d+\);$",
                      source[:projection[0]], "ordered history allocation")[1]
    first, last, indent, name, entries = _tensor_batch(source, ordered)
    split = next(i for i, (_, tensor) in enumerate(entries) if tensor == ordered) + 1
    if split >= len(entries) or not entries[split][1].startswith("lookup_hidden_inline"):
        raise ValueError("Drafter FIFO must precede the lookup allocation")
    fifo_start, fifo_end, fifo_indent, _, fifo_entries = _tensor_batch(source, fifo)
    if fifo_end > projection[0] or fifo_entries != [(f"{fifo}_ci", fifo)]:
        raise ValueError("Expected the guarded standalone Drafter projection FIFO")
    guarded = _unique(
        rf"(?m)^{indent}if \(\(0 < (worker_count_inline\d+)\)\) \{{\n"
        rf"{fifo_indent}uint32_t {fifo}_ci_shapes\[1\] = "
        rf"\{{static_cast<uint32_t>\(\(32768\) \* \(\1\)\)\}};\n",
        source[last:projection[0]], "Drafter FIFO worker guard",
    )
    worker = guarded[1]
    _unique(rf"(?m)^ +int64_t {worker} = std::min<int64_t>\(static_cast<int64_t>\(\w+\), 32\);$",
            source[last:projection[0]], "capped Drafter cluster count")
    if fifo_indent != indent + "    ":
        raise ValueError("Drafter FIFO must be local to the worker guard")
    guard_end = last + guarded.end()
    descriptor = (f"{fifo_indent}TensorCreateInfo {fifo}_ci("
                  f"{fifo}_ci_shapes, 1, DataType::FLOAT32, /*manual_dep=*/true);\n")
    if source[guard_end:fifo_start] != descriptor:
        raise ValueError("Unexpected Drafter FIFO descriptor or intervening statement")
    view = (
        f"{fifo_indent}const uint32_t lowlat_drafter_fifo_offset[] = {{0}};\n"
        f"{fifo_indent}const Tensor {fifo} = lowlat_drafter_fifo.view(\n"
        f"{fifo_indent}    {fifo}_ci_shapes, lowlat_drafter_fifo_offset, /*manual_dep=*/true);\n"
    )
    source = source[:guard_end] + view + source[fifo_end:]
    backing = (
        f"{indent}const uint32_t lowlat_drafter_fifo_shape[] = {{32 * 32768}};\n"
        f"{indent}TensorCreateInfo lowlat_drafter_fifo_info(\n"
        f"{indent}    lowlat_drafter_fifo_shape, 1, DataType::FLOAT32, /*manual_dep=*/true);\n"
    )
    backing += _render_tensor_batch(indent, f"{name}a", [*entries[:split], (
        "lowlat_drafter_fifo_info", "lowlat_drafter_fifo",
    )])
    backing += _render_tensor_batch(indent, f"{name}b", entries[split:])
    return source[:first] + backing + source[last:]


def _place_csa_choice(source):
    """Bind the bridge writer and both scalar readers to one slot per cycle."""
    bridge = _call(source, "bridge_readback")
    choice, = (name for name in _call_args(bridge, "inout") if name.startswith("shared_csa_choice_inline"))
    reads = re.findall(rf"get_tensor_data<int32_t>\({choice}, 1, (\w+)\);", source[bridge[1]:])
    if len(reads) != 2 or len(re.findall(rf"\b{choice}\b", source)) != 4:
        raise ValueError("Expected the bridge choice and two CSA scalar reads")
    for index in reads:
        _unique(rf"(?m)^ +uint32_t {index}\[1\] = \{{0\}};$", source, "CSA choice slot index")
    source = _drop_create_info(source, choice, 1, "1", "INT32")
    first, last, indent, name, entries = _tensor_batch(source, choice)
    batch = _render_tensor_batch(indent, name, [entry for entry in entries if entry[1] != choice])
    source = source[:first] + batch + source[last:]
    loop = _unique(r"(?m)^    for \(int64_t native_cycle = 0; native_cycle < native_cycles; native_cycle \+= 1\) \{\n",
                   source, "native cycle scratch loop")
    if indent != "        " or first < loop.end():
        raise ValueError("CSA choice must belong to the native cycle")
    return source[:loop.start()] + """    const uint32_t lowlat_csa_choice_shape[] = {static_cast<uint32_t>(native_cycles), 1};
    TensorCreateInfo lowlat_csa_choice_info(lowlat_csa_choice_shape, 2, DataType::INT32);
    auto lowlat_csa_choice_alloc = alloc_tensors(lowlat_csa_choice_info);
    const Tensor& lowlat_csa_choices = lowlat_csa_choice_alloc.get_ref(0);
""" + loop[0] + f"""        const uint32_t lowlat_csa_choice_row[] = {{1, 1}};
        const uint32_t lowlat_csa_choice_offset[] = {{static_cast<uint32_t>(native_cycle), 0}};
        const uint32_t lowlat_csa_choice_scalar[] = {{1}};
        const Tensor {choice} = lowlat_csa_choices.view(lowlat_csa_choice_row, lowlat_csa_choice_offset)
            .reshape(lowlat_csa_choice_scalar, 1);
""" + source[loop.end():]


def _gate_pack_overlap(source):
    sites = re.compile(
        r"(?m)^(?P<indent> +)// Spmd draft_tp8_pack_gate_rows[^\n]+\n"
        r"(?P<pack>.*?)(?P=indent)// Group draft_tp8_gate_up_channel_shards[^\n]+\n"
        r"(?P<gate>.*?)(?=^ *(?:// Spmd draft_tp8_swiglu_and_amax))", re.S,
    )

    def reorder(site):
        pack, gate, indent = (site[k] for k in ("pack", "gate", "indent"))
        pack_args = _unique(r"CoreTaskArgs (\w+);", pack, "Drafter pack")[1]
        gate_args = _unique(r"CoreTaskArgs (\w+);", gate, "Drafter gate")[1]
        _, routes, _, activation, _ = _args(pack, pack_args, "input")
        slots, packed, _, _ = _args(gate, gate_args, "input")
        producer = _unique(rf"{pack_args}_deps\[{pack_args}_deps_count\+\+\] = (\w+);",
                           pack, "route producer")[1]
        finish = _unique(r"TaskId (retired_\w+) = task_\d+_outs.task_id\(\);", pack, "pack completion")[1]
        for old, new in ((slots, routes), (packed, activation)):
            gate = _replace(gate, f"{gate_args}.add_input({old});", f"{gate_args}.add_input({new});", "gate input")
        gate = _replace(gate, f" = {finish};", f" = {producer};", "gate route dependency")
        return f"{indent}// Drafter gate projection\n{gate}{indent}// Drafter route packing\n{pack}"

    source, count = sites.subn(reorder, source)
    if count != 3:
        raise ValueError(f"Expected three generated Drafter Gate/Pack sites, got {count}")
    join = re.compile(r"(?s)(// Drafter route packing.*?TaskId (retired_\w+) = task_\d+_outs.task_id\(\);"
                      r".*?// Spmd draft_tp8_swiglu_and_amax[^\n]+\n.*?TaskId (params_t\d+)_deps)\[1\];"
                      r"(.*?)(\n +)\3\.set_dependencies\(")

    def both(match):
        prefix, packed, args, deps, indent = match.groups()
        return (f"{prefix}[2];{deps}{indent}{args}_deps[{args}_deps_count++] = {packed};"
                f"{indent}{args}.set_dependencies(")

    source, count = join.subn(both, source)
    if count != 3:
        raise ValueError("Generated activation does not join Gate and Pack completion")
    return source


def _lower_parent(source, eos):
    state = _unique(r"(?m)^    int32_t native_cycles = orch_args.scalar<int32_t>\(1\);$",
                    source, "private native depth")
    declarations = '''
    const uint32_t remaining_field[] = {2};
    const uint32_t last_token_field[] = {3};
    int64_t remaining = get_tensor_data<int64_t>(ext_s_request_state, 1, remaining_field);
    if (native_cycles < 1 || native_cycles > 8 ||
        ext_s_control.shapes[0] < native_cycles || ext_s_emitted.shapes[0] < native_cycles) {
        rt_report_fatal(SIMPLER_ERROR_INVALID_ARGS, "Invalid LowLat parent depth");
        return;
    }
'''
    stop = "remaining <= 0"
    if eos:
        stop += " || get_tensor_data<int64_t>(ext_s_request_state, 1, last_token_field) == 1"
    source = source[:state.end()] + declarations + f"    if ({stop}) return;\n" + source[state.end():]
    publish = _unique(r"// Task \d+: s6_publish_next_state\n +CoreTaskArgs (\w+);", source, "next-state publish")
    publish_args = publish[1]
    wire = _args(source, publish_args, "inout")[0]
    finalize = _unique(r"// Task \d+: s6_finalize_next_state\n +CoreTaskArgs (\w+);", source, "next-state finalize")
    finalize_args = finalize[1]
    ready = _unique(rf"rt_submit_aiv_task\(\d+, {finalize_args}\);\n +TaskId (\w+) = \w+.task_id\(\);",
                    source, "generation owner")[1]
    gate = _unique(r"(?m)^        if \(\(\(native_cycle \+ 1\) < static_cast<int64_t>\(native_cycles\)\)\) \{$",
                   source, "inter-cycle gate")
    boundary = f"""
            if ({'true' if eos else 'remaining <= 6'}) {{
                Tensor committed = ext_s_request_state;
                committed.owner_task_id = {ready};
                remaining = get_tensor_data<int64_t>(committed, 1, remaining_field);
                if (remaining <= 0) break;
"""
    if eos:
        boundary += f"""                Tensor eos_wire = {wire};
                eos_wire.owner_task_id = {ready};
                if (get_tensor_data<int64_t>(eos_wire, 1, last_token_field) < 0) break;
            }}
"""
    else:
        boundary += "            } else {\n                remaining -= 6;\n            }\n"
    source = source[:gate.end()] + boundary + source[gate.end():]
    if eos:
        for args, expression in (
            (publish_args, "add_input(s_emitted_bank)"),
            (finalize_args, f"add_inout({wire})"),
        ):
            first = re.search(rf"(?m)^        {args}\.add_scalar\(", source)
            if first is None:
                raise ValueError(f"Missing scalar boundary for {args}")
            source = source[:first.start()] + f"        {args}.{expression};\n" + source[first.start():]
    return source


def lower_cycles(files, role, fingerprint, *, output_dir=None):
    """Apply the audited Wave F and parent lowering to a fresh DSL generation."""
    from .decode_shapes import CONTEXT_CAPACITY as generated_capacity
    from .multicycle_source import MAX_SEQ_LEN as native_capacity

    if generated_capacity != native_capacity:
        raise ValueError(f"Native C4 kernels require max_seq_len={native_capacity}, got {generated_capacity}")
    if native_source.fingerprint() != fingerprint:
        raise ValueError("LowLat source changed during code generation")
    profile = PROFILES[role]
    leaf = "next_levels/l2_full_cycles/"
    chip_name = leaf + "orchestration/l2_full_cycles.cpp"
    config_name = leaf + "kernel_config.py"
    chip, config = files[chip_name], files[config_name]
    echo = role in mk1_source.ECHO_ROLES
    echo_fids = tuple(fid for fid, _ in _ECHO_REGISTRY.values()) if echo else ()
    config, chip = _reserve_fids(config, chip, (*_C4_FIDS, *mk1_source.FIDS[:2], *_MK2_FIDS, *echo_fids))
    selectors = _selectors(config)
    chip = _persistent_markov(chip, selectors)
    chip = _gate_pack_overlap(chip)
    chip = _lower_parent(chip, profile.eos)
    chip = _lower_mk1(chip, role)
    chip = _lower_c4(chip)
    chip = _lower_mk2(chip, role)
    host_name = "orchestration/host_orch.py"
    host = files[host_name]
    if echo:
        host, chip, config = _lower_echo_host(host, chip, config)
        chip = _lower_echo_prefetch(chip)
    chip = _place_csa_choice(_place_drafter_main_fifo(chip))
    native = wave_f_source.sources(eos=profile.eos)
    outputs = {}
    for spec in wave_f_source.kernels(eos=profile.eos):
        name = spec.operation
        kernel_path = spec.output_path
        if name.endswith("_eos"):
            original = name.removesuffix("_eos")
            kernel_path = kernel_path.replace("_eos.cpp", ".cpp")
        else:
            original = name
        fid, old_modes = selectors[original]
        if name in ("history_ring_unpack", "dspark_gather_kv", "lm_head_combine_gather",
                    "commit_target_features_to_history", "draft_tp8_commit_peer_history"):
            chip = _change_width(chip, fid, spec.blocks, 3 if name == "dspark_gather_kv" else 1)
        if name == "history_ring_unpack" and old_modes == ("IN", "INOUT", "IN"):
            call = _call(chip, "history_ring_unpack")
            indent, args = call[2:4]
            tensors = re.findall(rf"(?m)^{indent}{args}\.add_(?:inout|input)\([^)]+\);\n", call[5])
            if len(tensors) != 3 or "ordered_target_hidden" not in tensors[1] or "ring" not in tensors[2]:
                raise ValueError("Generated history unpack operands are unrecognized")
            before = "".join(tensors)
            after = tensors[0] + tensors[2] + tensors[1]
            chip = _replace(chip, before, after, "history unpack operand order")
            row_scalar = _unique(rf"(?m)^{indent}{args}\.add_scalar\(rows_\w+\);\n",
                                 call[5], "history unpack row extent")[0]
            chip = _replace(chip, row_scalar, "", "fixed native history row extent")
            config = _directions(config, original, old_modes, spec.directions)
            old_modes = spec.directions
        if old_modes != spec.directions:
            if not (name.startswith("markov_shard_bias_argmax_") or name.endswith("_eos")):
                raise ValueError(f"Wave F ABI changed for {name}: {old_modes} != {spec.directions}")
            config = _directions(config, original, old_modes, spec.directions)
        outputs[leaf + kernel_path] = native[spec.output_path]

    mk1 = mk1_source.build_mk1_sources(role)
    config = _register(config, [(fid, path, mk1_source.TENSOR_SIGNATURE)
                               for fid, path in zip(mk1_source.FIDS[:2], mk1, strict=True)])
    outputs.update({leaf + name: text for name, text in mk1.items()})
    outputs.update({leaf + name: text for name, text in _static_attention(selectors, chip).items()})
    c4 = mk2_source.score_c4_sources()
    c4_modes = ("IN", "IN", "IN", "INOUT", "IN", "IN", "IN", "IN", "IN",
                "INOUT", "INOUT", "INOUT", "INOUT", "INOUT", "IN", "INOUT", "INOUT")
    config = _register(config, [(fid, name, c4_modes) for fid, name in zip(_C4_FIDS, c4, strict=True)])
    outputs.update({leaf + name: text for name, text in c4.items()})
    chip = _replace(chip, '#include "tensor.h"\n', '#include "tensor.h"\n#include "dispatch.hpp"\n', "chip headers")
    outputs[host_name] = host
    for ordinal, tail in enumerate(mk2_source.attention_tails(role)):
        count = sum(mode != "scalar" for _, mode in tail.slots)
        for offset, (core, name) in enumerate((("aic", tail.cube), ("aiv", tail.vector))):
            index = 2 * ordinal + offset
            path = f"kernels/{core}/{name}.cpp"
            directions = tuple("INOUT" if j in _MK2_INOUT[index] else "IN" for j in range(count))
            config = _register(config, [(_MK2_FIDS[index], path, directions)])
            outputs[leaf + path] = mk2_source.attention_tail_source(role, ordinal, core)
    if echo:
        for path, text in echo_sources().items():
            fid, modes = _ECHO_REGISTRY[path.split("/")[-1].removesuffix(".cpp")]
            config = _register(config, [(fid, path, modes)])
            outputs[leaf + path] = text
        chip = _replace(chip, '#include "dispatch.hpp"\n',
                        '#include "dispatch.hpp"\n#include "request_carry.hpp"\n', "ECHO header")
        outputs[leaf + "orchestration/request_carry.hpp"] = native["orchestration/request_carry.hpp"]
    outputs[leaf + "orchestration/dispatch.hpp"] = native["orchestration/dispatch.hpp"]
    entry = 'void aicpu_orchestration_entry(const ChipTaskArgs& orch_args) {\n'
    chip = _replace(
        chip, entry,
        entry + '    if (rt_available_cluster_count() < 24) {\n'
        '        throw std::runtime_error("Native MK2 requires at least 24 mixed clusters");\n'
        '    }\n'
        '    if (rt_available_aiv_count() < 8) {\n'
        '        throw std::runtime_error("Native decode requires at least eight standalone AIVs");\n'
        '    }\n',
        "MK2 allocation admission",
    )
    outputs[chip_name] = chip
    outputs[config_name] = config
    if role in ("eight", "eight-eos"):
        dma, dma_audit = _select_dma_exchanges(files, leaf, selectors, output_dir=output_dir)
        outputs.update(dma)
        for path in dma:
            outputs[leaf + "report/original-dma-source/" + Path(path).name] = files[path]
        outputs["report/native-dma-acquire-selection.json"] = json.dumps(dma_audit, indent=2) + "\n"
    result = {**files, **outputs}
    result["report/native-cycle-source-selection.json"] = json.dumps({
        "profile": role,
        "source_sha256": fingerprint,
        "outputs": {name: sha256(text.encode()).hexdigest() for name, text in sorted(outputs.items())},
        "lowered": ["mk1", "mk2", "c4", "static_attention_nz", "wave_f",
                    "parent_eos" if profile.eos else "parent", *(["echo"] if echo else [])],
        "unlowered": [],
    }, indent=2) + "\n"
    return result


_DMA_EXCHANGES = (
    ("draft_tp8_publish_combined_stripe_fused", ("", "_0", "_1"), False),
    ("draft_tp8_publish_int8_middle_fused", ("", "_0", "_1"), False),
    ("draft_tp8_publish_o_group_fused", ("", "_0", "_1"), True),
    ("draft_tp8_publish_expert_amax_fused", ("", "_0", "_1"), True),
    ("c4_exchange_plan_fused", ("", "_0"), False),
)
_DMA_ABI = {
    "draft_tp8_publish_combined_stripe_fused": ("INOUT", "IN", "INOUT", "INOUT"),
    "draft_tp8_publish_int8_middle_fused": ("INOUT", "IN", "INOUT", "INOUT"),
    "draft_tp8_publish_o_group_fused": ("INOUT", "IN", "INOUT", "IN", "INOUT"),
    "draft_tp8_publish_expert_amax_fused": ("INOUT", "IN", "INOUT", "INOUT", "IN", "INOUT"),
    "c4_exchange_plan_fused": ("IN", "INOUT", "INOUT", "IN", "INOUT", "IN", "INOUT", "INOUT"),
}

# Certificates bind the audited pinned IR, generated implementation and entry wrapper.
# Only source locations and generated SSA spellings are canonicalized.
_DMA_CERTIFICATES = {
    # draft_tp8_publish_combined_stripe_fused
    ("fe5e8d6c562637bd9f33d63094b75860d3c9a73a52dbe320d397a6fcfc627d9c",
     "abaa33206a312e54deba62a1201dc501f990fd7ff98c1c3bc2e261a3bc79eed6"),
    # draft_tp8_publish_combined_stripe_fused_0
    ("0c6754b45766f458157891933c251673dafe56992d11f4c8f08e6227ed743ff4",
     "c2aa3d0963e0a5c7df73129f037f9af27b4824e863e581469cc17e2441fd0a57"),
    # draft_tp8_publish_combined_stripe_fused_1
    ("6d8145edeb74fd07fcec13656854c9de1ccf10872d3ecffe43cbe2c7e183d8df",
     "5dd02ba097205d73c45dc813a4227bbb62359c2dba122055f519bb49cc023df0"),
    # draft_tp8_publish_int8_middle_fused
    ("9d691861c1895ce81badbea0b428cd2e9cd6d05cae3a5aee954fbb062d6b4468",
     "8dfbaad641a22188b8ed2e21cb57ee4852a6e8ebd9035cb000ed958f3deb0c21"),
    # draft_tp8_publish_int8_middle_fused_0
    ("57198f356d6f92dab69fd6a3a06f0448cc4a504a078d8b4ef8fcc39b30e9b85b",
     "3adec8531d162b77c68673af896669227437e8f7ed6a3aec1d222beef4c22834"),
    # draft_tp8_publish_int8_middle_fused_1
    ("f70ecd7cb6847268dd74c4d5121ba449629672ba7d14d2283c9b7810e384761e",
     "2f780b3c2f6f3d3663e95786d40242ea25c839aff445c3d58d87cb19266ff6ae"),
    # draft_tp8_publish_o_group_fused
    ("2d12fa806a34c77597b919cdb5eb75702714d12556c61525c401a988157723ce",
     "869c3ac9053447a86ab216f410a10253cb1099f131910442479def2e8903bd83"),
    # draft_tp8_publish_o_group_fused_0
    ("e306f1f6e86616746cd0675b759bf1ad814f51d3b1044d67d13e445da099a334",
     "b9503a24d70517e3670b1ae394accb19c0521219b5c05363b6b7c0eb77b5f2d3"),
    # draft_tp8_publish_o_group_fused_1
    ("9f63fc6dc7a1fb08186d4665586d879538ec094ffa6d48d5eab07f952ae30153",
     "028636a761bc263cd2bd4a74501936747b88e95c3a9fc8650eb0ad1cb6bda6e3"),
    # draft_tp8_publish_expert_amax_fused
    ("574bdee7287e897e4499ade0e07c270091dc51691941a5bdfe4357410b145dad",
     "02d791c716a5f30052f6d80c7bdf07ef91fd11445fe037a91d42f71f081076b0"),
    # draft_tp8_publish_expert_amax_fused_0
    ("f58917a71cd43863af1cfa8eeedf30b539029a03cf3ffa4d1a3eb081e6450fa5",
     "adbeb1d3f9cc1b05017ff151c1d03fc88125b22bc04501991f6114b770a8a2c3"),
    # draft_tp8_publish_expert_amax_fused_1
    ("ce587634533976d9431d5f120b7705b14e52ce496aae73dec0f4b6f48896b96c",
     "aa1ad8abf66615b27ab1e4d9e8799ac38a7d206abd448c4a7709efccd77ce324"),
    # c4_exchange_plan_fused
    ("c8e58072636f6d20a947bfc78d400ecea4a37a650b75cc9c4ad74917d32bf015",
     "017330fe55090714bede661de2cbc153cf9ee825c59f5fcdbc50be4a92c4c9e9"),
    # c4_exchange_plan_fused_0
    ("ace22c40534f9ba67774eb29db0f8e620f0de1924b2c4509bd3f8b7d94ec204b",
     "e981032abe53369763587577f9eb84b947138bec3135d93fa5fb1d2c198b720a"),
}

_DMA_PTO_OPERATIONS = frozenset("""
    arith.addi arith.cmpi arith.constant arith.divsi arith.floordivsi arith.fptosi
    arith.index_cast arith.maxsi arith.muli arith.sitofp arith.subi arith.trunci
    pto.addptr pto.alloc_tile pto.barrier pto.cmo.cacheinvalid pto.comm.tnotify
    pto.comm.tput pto.comm.twait pto.fence.barrier_all pto.load pto.make_tensor_view
    pto.partition_view pto.subview pto.tadd pto.tadds pto.tcolexpandmul pto.tcvt
    pto.tdiv pto.texpands pto.tgather pto.tgetval pto.tload pto.tmax pto.tmaxs
    pto.tmins pto.tmrgsort pto.tmul pto.tmuls pto.trecip pto.trowexpand
    pto.trowexpandmul pto.trowmax pto.tsetval pto.tstore pto.tsub pto.tsubs
    return scf.for scf.if scf.yield
""".split())
_PTO_LOCATION = re.compile(r' loc\("(?:[^"\\]|\\.)*":\d+:\d+\)$')
_PTO_OPERATION = re.compile(r"(?:%[\w.$#]+(?:\s*,\s*%[\w.$#]+)*\s+=\s+)?([\w.]+)(?=\s|\(|$)")
_CPP_TOKEN = re.compile(r'(?P<comment>//[^\n]*|/\*.*?\*/)|"(?:[^"\\]|\\.)*"|[A-Za-z_]\w*|::|[^\s]', re.S)
_WHOLE_GM_ACQUIRE = "pto.cmo.cacheinvalid all #pto.address_space<gm>"
_WHOLE_GM_CMO = tuple("dcci ( ( __gm__ void * ) 0 , cache_line_t :: ENTIRE_DATA_CACHE ) ;".split())


def _dma_pto_proof(name, source, atomic_add):
    """Check the structured PTO region, including branch exits and loop backedges."""
    blocks = []
    seen_wait = False
    acquire = None
    counts = {op: 0 for op in ("wait", "notify", "dma_read", "return")}
    canonical = []
    symbols = {}

    def rename(match):
        return symbols.setdefault(match[0], f"%v{len(symbols)}")

    for raw in source.splitlines():
        line = raw.strip()
        if not line or line.startswith("//"):
            continue
        loc = _PTO_LOCATION.search(line)
        location = loc[0] if loc else None
        statement = line[:loc.start()] if loc else line
        canonical.append(re.sub(r"%[\w.$#]+", rename, statement))
        if acquire is not None:
            if statement != _WHOLE_GM_ACQUIRE or (tuple(blocks), location) != acquire:
                raise ValueError("Wait does not own the immediate compiler acquire")
            acquire = None
            continue
        if statement == 'module attributes {pto.target_arch = "a2a3"} {' and not blocks and len(canonical) == 1:
            blocks.append("module")
        elif statement.startswith(f"func.func @{name}(") and statement.endswith("{") and blocks == ["module"]:
            if len(canonical) != 2 or "vector" not in statement:
                raise ValueError("Expected the sole generated vector entry")
            blocks.append("entry")
        elif statement == "} else {" and blocks and blocks[-1] == "scf.if":
            blocks[-1] = "else"
        elif statement == "}" and blocks:
            blocks.pop()
        else:
            match = _PTO_OPERATION.match(statement)
            op = match[1] if match else ""
            if len(blocks) < 2:
                raise ValueError("Operation outside the audited PTO entry")
            if op == "pto.store":
                raise ValueError("Scalar GM store in the exchange")
            if op not in _DMA_PTO_OPERATIONS:
                raise ValueError(f"Unknown PTO operation: {op or statement}")
            if op == "pto.load" and seen_wait:
                raise ValueError("Scalar GM load reachable after TWAIT")
            if op == "pto.comm.twait":
                if "scf.for" in blocks or not location:
                    raise ValueError("Wait in a loop or without acquire provenance")
                counts["wait"] += 1
                seen_wait = True
                acquire = (tuple(blocks), location)
            elif op == "pto.comm.tnotify":
                mode = "atomic_add" if atomic_add else "set"
                if seen_wait or f"#pto<notify_op {mode}>" not in statement:
                    raise ValueError("Unexpected notify phase or store mode")
                counts["notify"] += 1
            elif statement == _WHOLE_GM_ACQUIRE:
                raise ValueError("Unpaired whole-GM cache operation")
            elif op == "pto.tload" and seen_wait:
                counts["dma_read"] += 1
            elif op == "return":
                if blocks != ["module", "entry"]:
                    raise ValueError("Unsupported return inside a region")
                counts["return"] += 1
            if op in ("scf.if", "scf.for"):
                if not statement.endswith("{"):
                    raise ValueError("Unsupported PTO region")
                blocks.append(op)
    if blocks or acquire is not None or not counts["dma_read"] or any(counts[k] != 1 for k in ("wait", "notify", "return")):
        raise ValueError("Incomplete single-wait DMA exchange")
    return sha256("\n".join(canonical).encode()).hexdigest()


def _dma_cpp_tokens(source):
    return tuple(token for token in _CPP_TOKEN.finditer(source) if token.lastgroup != "comment")


def _dma_cpp_digest(tokens, source):
    symbols = {}
    previous_end = 0
    lines = []
    for match in tokens:
        if not lines or "\n" in source[previous_end:match.start()]:
            lines.append([])
        previous_end = match.end()
        word = match[0]
        if re.search(r"_inline\d+|__ssa_v\d+|__rv_v\d+", word) and re.fullmatch(r"[A-Za-z_]\w*", word):
            word = symbols.setdefault(word, f"$v{len(symbols)}")
        lines[-1].append(word)
    return sha256("\n".join(" ".join(line) for line in lines).encode()).hexdigest()


def _cpp_comm_statement(tokens, operation):
    """Locate a complete qualified communication call in the compiler output."""
    names = tuple(token[0] for token in tokens)
    prefix = ("pto", "::", "comm", "::", operation, "(")
    starts = tuple(i for i in range(len(tokens)) if names[i:i + len(prefix)] == prefix)
    if len(starts) != 1:
        raise ValueError(f"Expected one C++ {operation} statement")
    start, = starts
    depth = 1
    for pos in range(start + len(prefix), len(tokens)):
        depth += (names[pos] == "(") - (names[pos] == ")")
        if depth == 0:
            if names[pos + 1:pos + 2] != (";",):
                break
            return start, pos + 2
    raise ValueError(f"Unterminated C++ {operation} statement")


def _lower_dma_exchange(name, pto_source, cpp_source, atomic_add):
    pto_sha = _dma_pto_proof(name, pto_source, atomic_add)
    tokens = _dma_cpp_tokens(cpp_source)
    cpp_sha = _dma_cpp_digest(tokens, cpp_source)
    if (pto_sha, cpp_sha) not in _DMA_CERTIFICATES:
        raise ValueError(f"Unreviewed pinned PTO/C++ pair: {pto_sha}/{cpp_sha}")
    _, end_wait = _cpp_comm_statement(tokens, "TWAIT")
    acquire = tokens[end_wait:end_wait + len(_WHOLE_GM_CMO)]
    if tuple(token[0] for token in acquire) != _WHOLE_GM_CMO:
        raise ValueError("Missing C++ acquire immediately after TWAIT")
    begin_notify, end_notify = _cpp_comm_statement(tokens, "TNOTIFY")
    if end_notify >= end_wait:
        raise ValueError("Notify must precede the receive phase")
    edits = [(acquire[0].start(), acquire[-1].end(), "")]
    if atomic_add:
        mode = tokens[end_notify - 3][0]
        declaration = ("pto", "::", "comm", "::", "NotifyOp", mode, "=", "pto", "::",
                       "comm", "::", "NotifyOp", "::", "AtomicAdd", ";")
        words = tuple(token[0] for token in tokens[:begin_notify])
        if words[-len(declaration):] != declaration:
            raise ValueError("C++ AtomicAdd mode differs from PTO")
        end = tokens[end_notify - 1].end()
        line = cpp_source.rfind("\n", 0, tokens[begin_notify].start()) + 1
        indent = cpp_source[line:tokens[begin_notify].start()]
        edits.append((end, end, f"\n{indent}pto::SetAtomicNone();"))
    lowered = cpp_source
    for first, last, text in sorted(edits, reverse=True):
        lowered = lowered[:first] + text + lowered[last:]
    return lowered, {"pto_sha256": pto_sha, "cpp_sha256": cpp_sha, "acquire_removed": 1,
                     "atomic_none_after_notify": int(atomic_add)}


def _select_dma_exchanges(files, leaf, selectors, *, output_dir=None):
    """Select only exchange sources whose complete pinned proof still matches."""
    chosen, audit = {}, {}
    for family, suffixes, atomic_add in _DMA_EXCHANGES:
        for suffix in suffixes:
            name = family + suffix
            ir_path = leaf + f"ptoas/{name}.pto"
            cpp_path = leaf + f"kernels/aiv/{name}.cpp"
            try:
                if selectors[name][1] != _DMA_ABI[family]:
                    raise ValueError("The registered tensor directions differ from the audited exchange ABI")
                # PTOAS writes its actual input to the current codegen directory.
                pto = (output_dir / ir_path).read_text() if output_dir is not None else files[ir_path]
                lowered, proof = _lower_dma_exchange(name, pto, files[cpp_path], atomic_add)
            except (KeyError, OSError, ValueError) as exc:
                audit[name] = {"status": "kept_original", "reason": str(exc)}
            else:
                chosen[cpp_path] = lowered
                audit[name] = {"status": "lowered", **proof}
    return chosen, audit


_EXPERT_ROLE_ENTRY = {"single": "l2_decode_fwd", "prefill": "prefill_tp8_fwd"}
_EXPERT_ND_LOAD = re.compile(
    r"(?m)^(?P<indent> +)(?P<type>GlobalTensor<int8_t, pto::Shape<1, 1, 1, "
    r"(?P<rows>256|512), (?P<columns>256|512)>, pto::Stride<(?P<stride>[^>]+)>, "
    r"pto::Layout::ND>) (?P<target>v\d+) = (?P=type)\((?P<address>[^,]+), v\d+, v\d+\);$"
)
_EXPERT_ND_GATE = re.compile(r"(v\d+) \+ \((v\d+) \+ (v\d+) \* (v\d+) \+ (v\d+)\)")
_EXPERT_ND_DOWN = re.compile(r"(v\d+) \+ \((v\d+) \+ (v\d+) \* (v\d+)\)")

_EXPERT_STRIDE_HELPERS = """static __aicore__ inline int64_t expert_spacing(
    __gm__ int8_t* first, __gm__ int8_t* up, __gm__ int8_t* down) {
    constexpr uint64_t matrix_bytes = 1024ULL * 1024;
    const uint64_t base = reinterpret_cast<uint64_t>(first);
    return reinterpret_cast<uint64_t>(up) == base + matrix_bytes &&
           reinterpret_cast<uint64_t>(down) == base + 2 * matrix_bytes ? 3 : 1;
}
static __aicore__ inline int64_t expert_w2_offset(int64_t rows, int64_t width, int64_t stride) {
    constexpr int64_t step = 4096;
    return ((rows / step) * step * stride + rows % step) * width;
}

"""


def _lower_expert_cube(source):
    """Convert the gate/up and down loads to NZ and support both expert spacings."""
    counts = {(256, 512): 0, (512, 256): 0}

    def convert(match):
        rows, columns = int(match["rows"]), int(match["columns"])
        shape_key = rows, columns
        if shape_key not in counts:
            return match[0]
        offset = match["address"]
        if shape_key == (256, 512):
            address = _EXPERT_ND_GATE.fullmatch(offset)
            if address is None or match["stride"] != "1048576, 1048576, 1048576, 4096, 1":
                raise ValueError("Unsupported generated expert gate/up ND descriptor")
            base, zero, row, nd_stride, column = address.groups()
            prefix = source[:match.start()]
            if f"const int64_t {zero} = 0;" not in prefix or f"const int64_t {nd_stride} = 4096;" not in prefix:
                raise ValueError("Unsupported generated expert gate/up address")
            if not re.search(rf"__gm__ int8_t\* {base} = PTOAS__GLOBAL_TENSOR_DATA\(v\d+\);", prefix):
                raise ValueError("Expert gate/up address has unexpected backing")
            offset = f"{base} + (({row} / 256) * expert_stride * 1048576 + {column} * 256 + ({row} % 256) * 32)"
        else:
            address = _EXPERT_ND_DOWN.fullmatch(offset)
            if address is None or match["stride"] != "131072, 131072, 131072, 256, 1":
                raise ValueError("Unsupported generated expert down ND descriptor")
            base, column, row, width = address.groups()
            offset = f"{base} + ({column} + expert_w2_offset({row}, {width}, expert_stride))"
        counts[shape_key] += 1
        shape = f"pto::Shape<1, {columns // 32}, {rows // 16}, 16, 32>"
        stride = f"pto::Stride<{rows * columns}, {rows * 32}, 512, 32, 1>"
        return (f'{match["indent"]}GlobalTensor<int8_t, {shape}, {stride}, pto::Layout::NZ> '
                f'{match["target"]}({offset}, {shape}(), {stride}());')

    updated = _EXPERT_ND_LOAD.sub(convert, source)
    if counts != {(256, 512): 4, (512, 256): 2}:
        raise ValueError(f"Unexpected routed expert descriptor coverage: {counts}")
    header = _unique(r"(?m)^static __aicore__ void exp_routed_balanced_aic\([^\n]+\) \{$",
                     updated, "routed expert Cube declaration")
    declaration = header[0].removesuffix(") {") + ", int64_t expert_stride) {"
    updated = updated[:header.start()] + _EXPERT_STRIDE_HELPERS + declaration + updated[header.end():]
    entry = updated.index('extern "C"')
    head, body = updated[:entry], updated[entry:]
    weights = tuple(re.finditer(r"(?m)^    __gm__ int8_t\* (w([132])_2d_\w+) = reinterpret_cast[^;]+;$", body))
    if tuple(weight[2] for weight in weights) != ("1", "3", "2"):
        raise ValueError("Unexpected routed expert entry weight order")
    pointer_args = ", ".join(weight[1] for weight in weights)
    after_weights = weights[-1].end()
    body = body[:after_weights] + f"\n    const int64_t expert_stride = expert_spacing({pointer_args});" + body[after_weights:]
    launch = _unique(r"(?m)^    exp_routed_balanced_aic\([^;]+\);$", body, "routed expert Cube entry call")
    body = body[:launch.end() - 2] + ", expert_stride);" + body[launch.end():]
    result = head + body
    if result.count("pto::Layout::NZ") != 6 or result.count("expert_stride") != 9:
        raise ValueError("Unexpected routed expert NZ or stride coverage")
    return result


def _lower_expert_views(source):
    """Bind each layer's W1, W3 and W2 views to their resident bank."""
    view = re.compile(
        r"(?m)^(?P<indent> +)Tensor (?P<name>routed_w(?P<matrix>[132])_(?!scale)\w+) = "
        r"(?P<root>ext_(?:s_)?routed_w[132])\.view\(\w+, (?P<offset>\w+)\);$"
    )
    matrices = {"1": 0, "3": 1, "2": 2}
    counts = {matrix: 0 for matrix in matrices}

    def bind(match):
        roots = ", ".join(match["root"][:-1] + matrix for matrix in ("1", "3", "2"))
        counts[match["matrix"]] += 1
        return (match[0] + f'\n{match["indent"]}{match["name"]} = packed_layer_weight('
                f'{match["name"]}, {roots}, {match["offset"]}[0], {matrices[match["matrix"]]});')

    updated = view.sub(bind, source)
    if set(counts.values()) != {5}:
        raise ValueError(f"Unexpected routed expert view coverage: {counts}")
    helper = _PACKED_EXPERT_VIEW + """
static Tensor packed_layer_weight(
    Tensor view, const Tensor& w1, const Tensor& w3, const Tensor& w2,
    uint32_t first_slot, uint32_t matrix
) {
    const Tensor* roots[] = {&w1, &w3, &w2};
    return lowlat_packed_expert(view, roots, first_slot / 257, matrix);
}
"""
    return _replace(updated, 'extern "C" {', helper + '\nextern "C" {', "expert orchestration entry")


def lower_experts(files, role, fingerprint, *, prefill_expert_layout="nd"):
    """Select the resident expert encoding for the single and prefill entries."""
    if native_source.fingerprint() != fingerprint:
        raise ValueError("LowLat source changed during code generation")
    entry = _EXPERT_ROLE_ENTRY[role]
    leaf = f"next_levels/{entry}/"
    cube = leaf + "kernels/aic/exp_routed_balanced_aic.cpp"
    chip = leaf + f"orchestration/{entry}.cpp"
    packed = role == "single" or prefill_expert_layout == "packed"
    outputs = {cube: _lower_expert_cube(files[cube]), chip: _lower_expert_views(files[chip])} if packed else {}
    layout = TARGET_EXPERT_LAYOUT if packed else "nd"
    if role == "prefill":
        host = "orchestration/host_orch.py"
        outputs[host] = files[host] + f"\n{PREFILL_EXPERT_LAYOUT_MARKER}{layout}\n"
    result = {**files, **outputs}
    result["report/native-expert-source-selection.json"] = json.dumps({
        "profile": role,
        "source_sha256": fingerprint,
        "outputs": {name: sha256(value.encode()).hexdigest() for name, value in outputs.items()},
        "lowered": ["resident_expert_nz"] if packed else [],
        "expert_weight_layout": layout,
        "unlowered": [],
    }, indent=2) + "\n"
    return result


@contextmanager
def use_native_lowering(role, fingerprint, *, prefill_expert_layout="nd"):
    """Scope a deterministic LowLat source conversion to one DSL compilation."""
    module = importlib.import_module("pypto.ir.compile")
    generate = module.generate
    def lower(transformed_program, output_dir, *args, **kwargs):
        files = generate(transformed_program, output_dir, *args, **kwargs)
        if role in _EXPERT_ROLE_ENTRY:
            return lower_experts(files, role, fingerprint, prefill_expert_layout=prefill_expert_layout)
        return lower_cycles(files, role, fingerprint, output_dir=Path(output_dir))

    module.generate = lower
    try:
        yield
    finally:
        module.generate = generate


def _validate_native_lowering():
    """Run the source-level lowering fixtures without compiling or opening a Worker."""
    import ast
    import unittest

    model_root = Path(__file__).resolve().parent
    suite = unittest.TestSuite()

    def add_case(check, *args):
        def run():
            check(*args)

        label = check.__name__.removeprefix("test_")
        if args:
            label += f" {args}"
        suite.addTest(unittest.FunctionTestCase(run, description=label))


    def _model_function(filename: str, name: str) -> ast.FunctionDef:
        module = ast.parse((model_root / filename).read_text())
        return next(node for node in module.body if isinstance(node, ast.FunctionDef) and node.name == name)

    def test_owned_csa_wires_deferred_projection_and_early_exchange() -> None:
        packed = _model_function("decode_csa_owned.py", "attention_csa_packed")
        for filename, name, parameter, predecessor in (
            ("decode_indexer.py", "indexer_original_leaves", "late_dep", "late_dep"),
            ("c4_epilogues.py", "exchange_and_plan", "current_layer_ready", "rms_tid"),
        ):
            call, = (
                node for node in ast.walk(packed)
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == name
            )
            keywords = {keyword.arg: keyword.value for keyword in call.keywords}
            if parameter in keywords:
                dependency = keywords[parameter]
            else:
                signature = _model_function(filename, name).args
                parameters = [arg.arg for arg in (*signature.posonlyargs, *signature.args)]
                dependency = call.args[parameters.index(parameter)]
            assert isinstance(dependency, ast.Name) and dependency.id == predecessor, name

    def test_dma_exchange_keeps_original_on_unsafe_post_wait_access() -> None:
        name = "c4_exchange_plan_fused"
        selectors = {name: (72, ("IN", "INOUT", "INOUT", "IN", "INOUT", "IN", "INOUT", "INOUT"))}
        location = 'loc("exchange.py":1:1)'
        for operation, reason in (
            ("%scalar = pto.load %ptr[%index] : !pto.ptr<i32>", "Scalar GM load reachable after TWAIT"),
            ("pto.unknown_side_effect", "Unknown PTO operation"),
        ):
            ir = f'''module attributes {{pto.target_arch = "a2a3"}} {{
  func.func @{name}(%ptr: !pto.ptr<i32>, %index: index) attributes {{pto.kernel_kind = "vector"}} {{
    pto.comm.twait(%ptr, %index) {location}
    pto.cmo.cacheinvalid all #pto.address_space<gm> {location}
    {operation}
    return
  }}
}}
'''
            files = {f"ptoas/{name}.pto": ir, f"kernels/aiv/{name}.cpp": "original source"}
            selected, audit = _select_dma_exchanges(files, "", selectors)
            assert selected == {}
            assert audit[name]["status"] == "kept_original"
            assert reason in audit[name]["reason"]

    def _generated_call(label, inputs=(), inouts=(), scalars=(), dependency=None):
        args = f"{label}_args"
        lines = [f"    // Task 1: {label}", f"    CoreTaskArgs {args};"]
        for mode, values in (("input", inputs), ("inout", inouts), ("scalar", scalars)):
            lines.extend(f"    {args}.add_{mode}({value});" for value in values)
        if dependency:
            lines.extend((
                f"    {args}_deps[{args}_deps_count++] = {dependency};",
                f"    {args}.set_dependencies({args}_deps, {args}_deps_count);",
            ))
        lines.append(f"    TaskOutputTensors {label}_done = rt_submit_aiv_task(1, {args});")
        return "\n".join(lines) + "\n"

    def _projection_calls(ordinal):
        scalars = ["rank_row"]
        if ordinal in (2, 3):
            scalars += ["bank", "epoch", "row"]
        projection = "".join((
            _generated_call("quant_pad_zero", inouts=["i8"]),
            _generated_call("proj_a_mm", ["packed", "wo_a"], ["proj_a"], ["base"]),
            _generated_call("quant", inouts=["act_scale", "i8"]),
            _generated_call("proj_b_mm", ["i8", "wo_b"], ["partial_all"]),
            _generated_call("oproj_dequant", ["partial_all", "act_scale", "wo_b_scale"], ["part_f32"],
                            dependency="proj_b_ready"),
            "    group_done_fixture[0] = task_done;\n",
        ))
        exchange = _generated_call("oproj_exchange_hc_fused", ["part_f32", "post", "comb", "x"],
                                   ["window", "signal", "out"], [*scalars, "window_ctx", "signal_ctx"],
                                   dependency="dequant_ready")
        manual = "".join("    " + line for line in projection.splitlines(keepends=True))
        return "    SIMPLER_SCOPE(ScopeMode::MANUAL) {\n" + manual + "    }\n" + exchange

    def test_mk2_projection_partial_is_owned_only_on_fallback(ordinal, batch):
        arguments = ", ".join(f"{name}_ci" for name in batch)
        eager = f"    TaskOutputTensors alloc_1 = alloc_tensors({arguments});\n"
        eager += "".join(f"    const Tensor& {name} = alloc_1.get_ref({i});\n" for i, name in enumerate(batch))
        old = eager + _projection_calls(ordinal)
        edits, exchange, operands = _mk2_projection_inputs(old, len(eager))
        tail = mk2_source.attention_tails("eight")[ordinal]
        launch = _mk2_launch(ordinal, tail, exchange, operands, set(_MK2_QK_SLOTS[ordinal]) | {
            "head_base", "group", "sink", "rope_cos", "rope_sin", "rope_swap", "compressed_blocks",
        })
        new = old
        for start, stop, replacement in sorted([*edits, launch], reverse=True):
            new = new[:start] + replacement + new[stop:]
        before_manual, manual = new.split("    SIMPLER_SCOPE(ScopeMode::MANUAL) {\n")
        projection, fused = manual.split("\n    if (mk2_pending) {\n")
        capture, fallback = projection.split("        } else {\n")
        submit, fallback_exchange = fused.split("    } else {\n")
        scope, fallback_allocation = before_manual.split("    if (!mk2_pending) {\n")
        assert "Tensor part_f32 = ext_d_main_proj_weight;" in scope
        remaining = [name for name in batch if name != "part_f32"]
        assert ("alloc_1 = alloc_tensors(" in scope) == bool(remaining)
        for index, name in enumerate(remaining):
            assert f"const Tensor& {name} = alloc_1.get_ref({index});" in scope
        assert new.count("alloc_tensors(part_f32_ci)") == 1
        assert "part_f32" not in capture + submit
        assert "mk2_proj_b_i32 = partial_all;" in capture
        assert "rt_submit_task(mk2_mix, mk2_args);" in submit
        assert "auto lowlat_part_f32 = alloc_tensors(part_f32_ci);" in fallback_allocation
        assert "part_f32 = lowlat_part_f32.get_ref(0);" in fallback_allocation
        assert "oproj_dequant_args.add_inout(part_f32);" in fallback
        assert "oproj_dequant_args.set_dependencies(" in fallback
        assert "oproj_exchange_hc_fused_args.add_input(part_f32);" in fallback_exchange
        assert "oproj_exchange_hc_fused_args.set_dependencies(" in fallback_exchange

    def test_mk2_qk_scratch_follows_its_full_width_anchor(ordinal, anchor, prior, following, rows, blocks):
        before = [f"prior_{i}" for i in range(prior)]
        neighbors = [*before, anchor, *following]
        original = "    TaskOutputTensors alloc_1 = alloc_tensors(" + ", ".join(f"{n}_ci" for n in neighbors) + ");\n"
        original += "".join(f"    const Tensor& {n} = alloc_1.get_ref({i});\n" for i, n in enumerate(neighbors))
        if ordinal in (2, 4):
            original += "    if (rank < 6) {\n        indexer_scratch();\n    }\n"
        qk_entries = _MK2_QK_SLOTS[ordinal]
        mi, li, oi, fifo = "partial_mi", "partial_li", "partial_oi", "qk_pipe"
        rope = ("sink", "rope_swap", "rope_cos", "rope_sin") if ordinal < 2 else (
            "sink", "rope_cos", "rope_sin", "rope_swap",
        )
        merge_inputs = (mi, li, oi, "compressed_lens") if ordinal == 3 else (mi, li, oi)
        fifo_per_block = 2048 if ordinal in (2, 4) else 8192
        cohort = (
            "    for (int64_t cohort_inline1 = 0; cohort_inline1 < 2; cohort_inline1 += 1) {\n"
            "        const int half = cohort_inline1;\n"
            f"        uint32_t {mi}_ci_shapes[2] = {{{rows // 2}, 1}};\n"
            f"        uint32_t {fifo}_ci_shapes[1] = {{static_cast<uint32_t>(({fifo_per_block}) * ({blocks}))}};\n"
        )
        qk_scalars = ("cmp_blocks", "half", "head") if ordinal == 3 else ("half", "head")
        dependency = "plan_ready" if ordinal in (2, 4) else None
        tasks = _generated_call("qk_pv", qk_entries, scalars=qk_scalars, dependency=dependency)
        tasks += _generated_call("merge_norm", (*merge_inputs, *rope))
        original += cohort + "".join("    " + line for line in tasks.splitlines(keepends=True)) + "    }\n"
        fallback = "    } else {\n        fallback_allocations();\n"
        loop_end = len(original)
        original += fallback
        loop = re.search(r"(?m)^( +)for \(int64_t (cohort_inline\d+).+\n", original)
        qk = _call(original, "qk_pv", loop.end())
        merge = _call(original, "merge_norm", qk[1])
        (first, last, capture), _, placement = _mk2_attention_inputs(
            original, ordinal, loop, loop_end, qk, merge, "packed",
        )
        assert "alloc_tensors" not in capture
        assert f"mk2_upstream = {dependency or 'TaskId::invalid()'};" in capture
        assert "mk2_pending = true;" in capture
        result = _place_mk2_qk_scratch(original[:first] + capture + original[last:], *placement)
        fifo_elements = 196608 if ordinal == 3 else 49152
        assert f"lowlat_qk_fifo_{ordinal}[] = {{{fifo_elements}}}" in result
        assert f"lowlat_partial_rows_{ordinal}[] = {{{rows}, 1}}" in result
        assert f"lowlat_qk_info_{ordinal}(lowlat_qk_fifo_{ordinal}, 1, DataType::FLOAT32, /*manual_dep=*/true)" in result
        bindings = re.findall(r"const Tensor& (\w+) = \w+\.get_ref\(\d+\);", result)
        assert bindings == [*before, anchor, mi, li, oi, fifo, *following]
        assert result.index(f"const Tensor& {fifo}") < result.index("mk2_pending = true;")
        if ordinal in (2, 4):
            assert result.index(f"const Tensor& {fifo}") < result.index("indexer_scratch();")
        assert result.endswith(fallback)

    def test_persistent_markov_drops_only_the_obsolete_send_rows_slot():
        source = """        TaskId markov__rv_v2 = last;
        for (int64_t step_inline1 = 0; step_inline1 < 5; step_inline1 += 1) {
            uint32_t send_rows_inline2_ci_shapes[2] = {8, 16};
            TensorCreateInfo send_rows_inline2_ci(send_rows_inline2_ci_shapes, 2, DataType::FLOAT32);
            TaskOutputTensors alloc_45 = alloc_tensors(winners_ci, fifo_ci, send_rows_inline2_ci);
            const Tensor& winners = alloc_45.get_ref(0);
            const Tensor& fifo = alloc_45.get_ref(1);
            const Tensor& send_rows_inline2 = alloc_45.get_ref(2);
"""
        score = _generated_call("markov_shard_bias_argmax", ("input", "weights", "logits"), ("winners", "fifo"),
                                ("chunks", "step_inline1", "vocab_start"))
        score = score.replace("// Task 1: markov_shard_bias_argmax",
                              "// Group markov_shard_bias_argmax: MixedKernels")
        exchange = _generated_call("markov_native_exchange_step", ("winners", "epoch", "w1"),
                                   ("pairs", "send_rows_inline2", "arrivals", "ids", "embeddings"),
                                   ("chunks", "rank", "bank", "step_inline1", "pairs_ctx", "arrivals_ctx"))
        source += "".join("        " + line for line in (score + exchange).splitlines(keepends=True))
        source += "        }\n        TaskId markov_done = markov__rv_v2;\n"
        result = _persistent_markov(source, {"markov_shard_bias_argmax_aic": (82, ()),
                                            "markov_shard_bias_argmax_aiv": (83, ())})
        assert "send_rows" not in result and "alloc_45.get_ref(2)" not in result
        assert "alloc_45 = alloc_tensors(winners_ci, fifo_ci);" in result
        assert "winners = alloc_45.get_ref(0);" in result and "fifo = alloc_45.get_ref(1);" in result
        assert "native_cycle % 2, pairs_ctx, arrivals_ctx, last);" in result

    def test_drafter_fifo_view_fits_all_supported_launch_widths(workers):
        dims = ["projected", "main_x", "ordered_target_hidden_inline1", "lookup_hidden_inline2"]
        dims += [f"context_{i}" for i in range(12)]
        source = "        TaskOutputTensors alloc_1 = alloc_tensors(" + ", ".join(f"{n}_ci" for n in dims) + ");\n"
        source += "".join(f"        const Tensor& {n} = alloc_1.get_ref({i});\n" for i, n in enumerate(dims))
        source += """        int32_t available = rt_available_cluster_count();
        int64_t worker_count_inline3 = std::min<int64_t>(static_cast<int64_t>(available), 32);
        if ((0 < worker_count_inline3)) {
            uint32_t gm_pipe_buffer_0_ci_shapes[1] = {static_cast<uint32_t>((32768) * (worker_count_inline3))};
            TensorCreateInfo gm_pipe_buffer_0_ci(gm_pipe_buffer_0_ci_shapes, 1, DataType::FLOAT32, /*manual_dep=*/true);
            TaskOutputTensors alloc_20 = alloc_tensors(gm_pipe_buffer_0_ci);
            const Tensor& gm_pipe_buffer_0 = alloc_20.get_ref(0);
"""
        launch = _generated_call("dspark_main_proj", inouts=("projected", "gm_pipe_buffer_0"),
                                 dependency="history_ready")
        source += "".join("        " + line for line in launch.splitlines(keepends=True)) + "        }\n"
        result = _place_drafter_main_fifo(source)
        head, view = result.split("        if ((0 < worker_count_inline3)) {")
        assert "ordered_target_hidden_inline1_ci, lowlat_drafter_fifo_info);" in head
        assert "alloc_1b = alloc_tensors(lookup_hidden_inline2_ci, " in head
        assert "lowlat_drafter_fifo = alloc_1a.get_ref(3);" in head
        assert "context_11 = alloc_1b.get_ref(12);" in head
        assert "alloc_tensors" not in view and "alloc_20" not in result
        assert "lowlat_drafter_fifo_offset[] = {0}" in view and "/*manual_dep=*/true" in view
        extent, = re.findall(r"lowlat_drafter_fifo_shape\[\] = \{32 \* (\d+)\}", head)
        per_worker, = re.findall(r"\(\((\d+)\) \* \(worker_count_inline3\)\)", view)
        assert int(extent) == int(per_worker) == 32768
        assert int(per_worker) * workers <= int(extent) * 32
        assert "dspark_main_proj_args_deps_count++] = history_ready;" in view

    def test_csa_choice_bridge_and_scalar_reads_share_only_the_current_cycle():
        choice = "shared_csa_choice_inline1"
        source = """    for (int64_t native_cycle = 0; native_cycle < native_cycles; native_cycle += 1) {
        uint32_t shared_csa_choice_inline1_ci_shapes[1] = {1};
        TensorCreateInfo shared_csa_choice_inline1_ci(shared_csa_choice_inline1_ci_shapes, 1, DataType::INT32);
        TaskOutputTensors alloc_15 = alloc_tensors(before_ci, shared_csa_choice_inline1_ci, after_ci);
        const Tensor& before = alloc_15.get_ref(0);
        const Tensor& shared_csa_choice_inline1 = alloc_15.get_ref(1);
        const Tensor& after = alloc_15.get_ref(2);
"""
        bridge = _generated_call("bridge_readback", inouts=("local_ids", choice), dependency="peer_visible")
        source += "".join("    " + line for line in bridge.splitlines(keepends=True))
        for read in ("normal", "tail"):
            source += f"        uint32_t {read}_index[1] = {{0}};\n"
            source += f"        int32_t {read} = get_tensor_data<int32_t>({choice}, 1, {read}_index);\n"
        result = _place_csa_choice(source + "    }\n")
        before, loop = result.split("    for (int64_t native_cycle")
        assert "lowlat_csa_choice_shape[] = {static_cast<uint32_t>(native_cycles), 1}" in before
        assert "alloc_15 = alloc_tensors(before_ci, after_ci);" in loop
        assert "after = alloc_15.get_ref(1);" in loop
        assert f"const Tensor {choice} = lowlat_csa_choices.view(" in loop
        assert "lowlat_csa_choice_offset[] = {static_cast<uint32_t>(native_cycle), 0}" in loop
        assert ".reshape(lowlat_csa_choice_scalar, 1);" in loop
        assert f"bridge_readback_args.add_inout({choice});" in loop
        assert loop.count(f"get_tensor_data<int32_t>({choice}, 1,") == 2
        slots = [range(i * 4, i * 4 + 4) for i in range(8)]
        assert len({byte for slot in slots for byte in slot}) == 32

    add_case(test_owned_csa_wires_deferred_projection_and_early_exchange)
    add_case(test_dma_exchange_keeps_original_on_unsafe_post_wait_access)
    for ordinal, batch in enumerate((
        ("proj_a", "part_f32", "partial_all"),
        ("part_f32", "partial_all"),
        ("partial_all", "part_f32"),
        ("proj_a", "partial_all", "part_f32", "act_scale"),
        ("part_f32",),
    )):
        add_case(test_mk2_projection_partial_is_owned_only_on_fallback, ordinal, batch)
    for case in (
        (0, "packed", 8, ("o_r_all", "o_i8_all", "scale_all", "partial_all"), 96, 3),
        (1, "packed", 8, ("o_r_all", "o_i8_all", "scale_all", "partial_all"), 96, 3),
        (2, "descriptors", 12, (), 1920, 12),
        (3, "page_runs", 13, ("o_r_all", "o_i8_all"), 6240, 12),
        (4, "descriptors", 12, (), 1920, 12),
    ):
        add_case(test_mk2_qk_scratch_follows_its_full_width_anchor, *case)
    add_case(test_persistent_markov_drops_only_the_obsolete_send_rows_slot)
    for workers in (1, 16, 24, 32):
        add_case(test_drafter_fifo_view_fits_all_supported_launch_widths, workers)
    add_case(test_csa_choice_bridge_and_scalar_reads_share_only_the_current_cycle)
    return unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run the LowLat source lowering checks without a Worker.")
    parser.add_argument("-p", "--platform", choices=("a2a3", "a2a3sim"), default="a2a3")
    parser.add_argument("--sim", action="store_true", help="Accept the simulator runner's execution flag.")
    parser.add_argument("-d", "--device", type=int, default=0, help="Accept the device runner's allocation.")
    parser.parse_args()
    raise SystemExit(0 if _validate_native_lowering() else 1)
