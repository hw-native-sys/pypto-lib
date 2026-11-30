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
import re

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


def _mk2_attention_inputs(source, ordinal, loop, loop_end, qk, merge):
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
    code = [
        f"const uint32_t lowlat_partial_rows[] = {{{rows}, 1}};",
        f"const uint32_t lowlat_partial_values[] = {{{rows}, 512}};",
        f"const uint32_t lowlat_qk_fifo[] = {{{2 * int(fifo_size[1]) * block_num}}};",
        "TensorCreateInfo lowlat_partial_info(lowlat_partial_rows, 2, DataType::FLOAT32);",
        "TensorCreateInfo lowlat_values_info(lowlat_partial_values, 2, DataType::FLOAT32);",
        "TensorCreateInfo lowlat_qk_info(lowlat_qk_fifo, 1, DataType::FLOAT32, /*manual_dep=*/true);",
        "auto lowlat_qk = alloc_tensors(lowlat_partial_info, lowlat_partial_info, lowlat_values_info, lowlat_qk_info);",
    ]
    for index, name in enumerate((*partial_names, fifo)):
        code.append(f"const Tensor& {name} = lowlat_qk.get_ref({index});")
    for name, value in bindings.items():
        if name not in ("head_base", "group", "compressed_blocks"):
            code.append(f"mk2_{name} = {value};")
    for name in ("head_base", "group", "compressed_blocks"):
        if name in bindings:
            code.append(f"mk2_{name} = static_cast<uint64_t>({bindings[name]});")
    predecessor = upstream[0] if upstream else "TaskId::invalid()"
    code.extend((f"mk2_upstream = {predecessor};", "mk2_pending = true;"))
    replacement = loop.start(), loop_end, "".join(indent + line + "\n" for line in code)
    return replacement, bindings.keys()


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
    captures = "".join(pad[2] + "    " + f"mk2_{name} = {value};\n" for name, value in capture.items())
    captures += f"{pad[2]}    mk2_row_base = {base};\n"
    old = source[pad[0]:end]
    replacement = f"{pad[2]}if (mk2_pending) {{\n{captures}{pad[2]}}} else {{\n"
    replacement += "".join("    " + line if line.strip() else line for line in old.splitlines(keepends=True))
    replacement += f"{pad[2]}}}\n"
    return (pad[0], end, replacement), exchange, tensors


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
    for ordinal, (loop, tail) in enumerate(zip(loops, tails, strict=True)):
        end = re.search(rf"(?m)^{loop[1]}\}}\n", source[loop.end():])
        if end is None:
            raise ValueError(f"Missing end of the MK2 cohort at site {ordinal}")
        end = loop.end() + end.end()
        qk = _call(source, r"qk_pv(?:_\d+)?", loop.end())
        merge = _call(source, r"merge_norm(?:_\d+)?", qk[1])
        if not (loop.end() < qk[0] < merge[0] < merge[1] < end):
            raise ValueError(f"QK and Merge are not in the same generated cohort at site {ordinal}")
        capture, attention_inputs = _mk2_attention_inputs(source, ordinal, loop, end, qk, merge)
        edits.append(capture)
        projection, exchange, tensors = _mk2_projection_inputs(source, end)
        edits.append(projection)
        edits.append(_mk2_launch(ordinal, tail, exchange, tensors, attention_inputs))
    for start, stop, insertion in sorted(edits, reverse=True):
        source = source[:start] + insertion + source[stop:]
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
    pairs, arrivals, ids, embeddings = (
        name for name in _call_args(exchange, "inout") if not name.startswith("send_rows")
    )
    active, _, _, exchange_step, pairs_ctx, arrivals_ctx = _call_args(exchange, "scalar")
    if scored_winners != winners or active != chunks or step != start[3] or exchange_step != step:
        raise ValueError("Generated Markov score and exchange run in different loops")
    alloc = _unique(r"(?m)^ +const Tensor& " + re.escape(fifo) + r" = .*?;\n", body, "Markov FIFO")
    allocation = "".join(line[4:] for line in body[:alloc.end()].splitlines(keepends=True))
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


def lower_cycles(files, role, fingerprint):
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
    def lower(*args, **kwargs):
        files = generate(*args, **kwargs)
        if role in _EXPERT_ROLE_ENTRY:
            return lower_experts(files, role, fingerprint, prefill_expert_layout=prefill_expert_layout)
        return lower_cycles(files, role, fingerprint)

    module.generate = lower
    try:
        yield
    finally:
        module.generate = generate
