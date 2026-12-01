# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import ast
from pathlib import Path
import re

import pytest

_MODEL = Path(__file__).resolve().parents[2] / "models/deepseek_v4_flash_lowlat"


def _model_function(filename: str, name: str) -> ast.FunctionDef:
    module = ast.parse((_MODEL / filename).read_text())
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
    from models.deepseek_v4_flash_lowlat.native_lowering import _select_dma_exchanges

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


@pytest.mark.parametrize(("ordinal", "batch"), [
    (0, ("proj_a", "part_f32", "partial_all")),
    (1, ("part_f32", "partial_all")),
    (2, ("partial_all", "part_f32")),
    (3, ("proj_a", "partial_all", "part_f32", "act_scale")),
    (4, ("part_f32",)),
])
def test_mk2_projection_partial_is_owned_only_on_fallback(ordinal, batch):
    from models.deepseek_v4_flash_lowlat import mk2_source, native_lowering as lowering

    arguments = ", ".join(f"{name}_ci" for name in batch)
    eager = f"    TaskOutputTensors alloc_1 = alloc_tensors({arguments});\n"
    eager += "".join(f"    const Tensor& {name} = alloc_1.get_ref({i});\n" for i, name in enumerate(batch))
    old = eager + _projection_calls(ordinal)
    edits, exchange, operands = lowering._mk2_projection_inputs(old, len(eager))
    tail = mk2_source.attention_tails("eight")[ordinal]
    launch = lowering._mk2_launch(ordinal, tail, exchange, operands, set(lowering._MK2_QK_SLOTS[ordinal]) | {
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


@pytest.mark.parametrize(("ordinal", "anchor", "prior", "following", "rows", "blocks"), [
    (0, "packed", 8, ("o_r_all", "o_i8_all", "scale_all", "partial_all"), 96, 3),
    (1, "packed", 8, ("o_r_all", "o_i8_all", "scale_all", "partial_all"), 96, 3),
    (2, "descriptors", 12, (), 1920, 12),
    (3, "page_runs", 13, ("o_r_all", "o_i8_all"), 6240, 12),
    (4, "descriptors", 12, (), 1920, 12),
])
def test_mk2_qk_scratch_follows_its_full_width_anchor(ordinal, anchor, prior, following, rows, blocks):
    from models.deepseek_v4_flash_lowlat import native_lowering as lowering

    before = [f"prior_{i}" for i in range(prior)]
    neighbors = [*before, anchor, *following]
    original = "    TaskOutputTensors alloc_1 = alloc_tensors(" + ", ".join(f"{n}_ci" for n in neighbors) + ");\n"
    original += "".join(f"    const Tensor& {n} = alloc_1.get_ref({i});\n" for i, n in enumerate(neighbors))
    if ordinal in (2, 4):
        original += "    if (rank < 6) {\n        indexer_scratch();\n    }\n"
    qk_entries = lowering._MK2_QK_SLOTS[ordinal]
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
    qk = lowering._call(original, "qk_pv", loop.end())
    merge = lowering._call(original, "merge_norm", qk[1])
    (first, last, capture), _, placement = lowering._mk2_attention_inputs(
        original, ordinal, loop, loop_end, qk, merge, "packed",
    )
    assert "alloc_tensors" not in capture
    assert f"mk2_upstream = {dependency or 'TaskId::invalid()'};" in capture
    assert "mk2_pending = true;" in capture
    result = lowering._place_mk2_qk_scratch(original[:first] + capture + original[last:], *placement)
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
    from models.deepseek_v4_flash_lowlat.native_lowering import _persistent_markov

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


@pytest.mark.parametrize("workers", [1, 16, 24, 32])
def test_drafter_fifo_view_fits_all_supported_launch_widths(workers):
    from models.deepseek_v4_flash_lowlat.native_lowering import _place_drafter_main_fifo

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
    from models.deepseek_v4_flash_lowlat.native_lowering import _place_csa_choice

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
