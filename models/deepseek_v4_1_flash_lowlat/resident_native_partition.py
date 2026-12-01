# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Partition the prebuilt DSpark stock orchestrator at settled layer boundaries."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re


@dataclass(frozen=True)
class TensorLayout:
    name: str
    shape: tuple[int, ...]
    dtype: str


REFERENCED_TENSOR = re.compile(r"const Tensor& (ext_\w+) = orch_args\.tensor\((\d+)\)\.ref\(\);")
ALLOC_REF = re.compile(r"^( +)const Tensor& (\w+) = alloc_(\d+)\.get_ref\(\d+\);$", re.M)
STOCK_WINDOWS = (
    "a_rs", "a_ag", "a_sig", "m_rs", "m_ag", "m_sig", "row_win", "pool_win", "i_sig",
    "e_value", "e_vsig", "e_stats", "e_ssig", "pairs", "h_sig", "host_table",
    "main_window", "main_signal", "d_a_rs", "d_a_ag", "d_a_sig",
    "d_m_rs", "d_m_ag", "d_m_sig", "markov_pairs", "markov_signal",
)


def _only(pattern, source):
    matches = list(re.finditer(pattern, source, re.M))
    if len(matches) != 1:
        raise ValueError(f"Expected one generated rank-orchestrator field for {pattern!r}, got {len(matches)}")
    return matches[0]


def _layout(name, source):
    dimensions = _only(rf"^ +uint32_t {name}_ci_shapes\[\d+\] = \{{([0-9, ]+)\}};", source)
    dtype = _only(rf"^ +TensorCreateInfo {name}_ci\([^;]*DataType::([A-Z0-9]+)\);", source)
    return TensorLayout(name, tuple(map(int, dimensions[1].split(","))), dtype[1])


def _carry_fields(source):
    result = {}
    for short, stem in (("x", "x"), ("pre", "pre"), ("z", "state_z"), ("squares", "state_squares")):
        start = _only(rf"^    Tensor ({stem}_inline\d+)__rv_v2 = (\w+);$", source)
        entry = _only(rf"^    Tensor {start[2]} = (\w+);$", source)
        next_value = _only(rf"^        {start[1]}__rv_v2 = (\w+);$", source)[1]
        output = _only(rf"^        Tensor {next_value} = (\w+);$", source)[1]
        for _ in range(4):
            if re.search(rf"^        const Tensor& {output} = alloc_\d+\.get_ref", source, re.M):
                break
            output = _only(rf"^        Tensor {output} = (\w+);$", source)[1]
        result[short] = (start[1] + "__rv_v2", entry[1], output)
    return result


def _parse_windows(host):
    sizes = {name: int(size) for name, size in re.findall(
        r'CommBufferSpec\(name="([^"]+)", dtype="opaque", count=(\d+)', host
    )}
    descriptors = re.findall(
        r'_ta_0.add_tensor\(__comm_d0\[rank__idx_v0\]\.buffers\["([^"]+)"\]'
        r"\.tensor\(shapes=\(([0-9, ]+)\), dtype=DataType\.([A-Z0-9]+)\)", host
    )
    if len(descriptors) != len(STOCK_WINDOWS) or len(sizes) != len(descriptors):
        raise ValueError("The runtime communication-domain layout does not match the EP8 stock graph")
    return [
        {"name": logical, "shape": tuple(map(int, dims.split(","))), "dtype": dtype, "size": sizes[physical]}
        for logical, (physical, dims, dtype) in zip(STOCK_WINDOWS, descriptors, strict=True)
    ]


def partition(source: str, host: str, *, full_target=False):
    """Use caller-owned carry buffers and preserve stock task submissions within each phase."""
    external = REFERENCED_TENSOR.findall(source)
    if [int(index) for _, index in external] != list(range(len(external))):
        raise ValueError("Unrecognized chip tensor ordering")
    if [name[4:] for name, _ in external[-len(STOCK_WINDOWS):]] != list(STOCK_WINDOWS):
        raise ValueError("Unrecognized logical communication windows")

    outer = _only(r"^    for \(int64_t (layer_inline\d+) = 0; \1 < 40; \1 \+= 1\) \{$", source)
    close = re.search(r"^    }$", source[outer.end():], re.M)
    if close is None:
        raise ValueError("Unrecognized target loop")
    tail_start = outer.end() + close.end()
    top = source[:outer.start()]
    layers = source[outer.end():tail_start] + "\n"
    end = source[tail_start:]
    layer_var = outer[1]
    carry = _carry_fields(source[:tail_start])
    persistent = [_layout(match[2], source) for match in ALLOC_REF.finditer(top)
                  if match[3] in ("0", "1") and match[2] not in {entry for _, entry, _ in carry.values()}]
    for short, (_, _, output) in carry.items():
        geom = _layout(output, source)
        persistent.append(TensorLayout("carry_" + short, (41, *geom.shape), geom.dtype))
    if full_target:
        persistent.append(TensorLayout("engram_x", (16, 4, 5120), "FLOAT32"))
    ext = {entry.name: len(external) + i for i, entry in enumerate(persistent)}
    def ref(name):
        return f"orch_args.tensor({ext[name]}).ref()"

    for field in persistent:
        if field.name != "engram_x" and not field.name.startswith("carry_"):
            match = _only(rf"^    const Tensor& {field.name} = alloc_[01]\.get_ref\(\d+\);$", top)
            top = top.replace(match[0], f"    const Tensor& {field.name} = {ref(field.name)};", 1)

    for short, (runtime_name, entry, output) in carry.items():
        def expr(index, field=short):
            return f"resident_carry_view({ref('carry_' + field)}, {index})"

        if short in ("x", "pre"):
            match = _only(rf"^    const Tensor& {entry} = alloc_[01]\.get_ref\(\d+\);$", top)
            top = top.replace(match[0], f"    const Tensor {entry} = {expr('0')};", 1)
        alias = _only(rf"^    Tensor {runtime_name} = \w+;$", top)
        top = top.replace(alias[0], f"    Tensor {runtime_name} = {expr('resident_begin')};", 1)
        out = _only(rf"^        const Tensor& {output} = alloc_\d+\.get_ref\(\d+\);$", layers)
        layers = layers.replace(out[0], f"        const Tensor {output} = {expr(layer_var + ' + 1')};", 1)

    # Prefix submits only when the cycle starts. The emitted views and scalar
    # expressions still run, so later phases bind the same resident tensors.
    prefix_start = _only(r"^    // Task 0: dspark_epoch_snapshot$", top).start()
    prefix = top[prefix_start:]
    if re.search(r"task_\d+_outs\.get_ref", prefix):
        raise ValueError("Prefix depends on dynamically allocated task outputs")
    prefix = re.sub(r"= (rt_submit_\w+\([^;]*\));", r"= resident_initialize ? \1 : TaskOutputTensors{};", prefix)
    top = top[:prefix_start] + prefix

    # Those producers settled in the earlier launch. Their persistent buffers
    # and IPC signals remain valid, but their scheduler task IDs do not.
    retained_ids = set(re.findall(r"^    TaskId (\w+) = ", prefix, re.M))
    for task in retained_ids:
        dependency = rf"^( +)(\w+_deps\[\w+_deps_count\+\+\] = {task};)$"
        layers = re.sub(dependency, rf"\1if ({task}.is_valid()) \2", layers, flags=re.M)

    top = re.sub(r"^    TaskOutputTensors alloc_[01] = alloc_tensors\([^\n]+\);\n", "", top, flags=re.M)

    # The epoch base and acceptance-log slot stay in caller-owned storage
    # throughout the phases that belong to this cycle.
    scalar_declarations = """
    const int64_t resident_begin = orch_args.scalar<int64_t>(27);
    const int64_t resident_end = orch_args.scalar<int64_t>(28);
    const bool resident_initialize = orch_args.scalar<int64_t>(29) != 0;
    const bool resident_finish = orch_args.scalar<int64_t>(30) != 0;
    if (resident_begin < 0 || resident_end > 40 || resident_begin > resident_end ||
        (resident_initialize && resident_begin != 0) || (resident_finish && resident_end != 40)) return;
"""
    if full_target:
        scalar_declarations += """
    const int64_t resident_aux = orch_args.scalar<int64_t>(31);
    if (resident_aux == 1 && (resident_begin != 1 || resident_end != 2)) return;
    if (resident_aux == 2 && (resident_begin != 37 || !resident_finish)) return;
"""
        # Engram before native layer 1 consumes carry_x[1]. Publish it to a
        # separate bank so the stock projection never aliases its source.
        geometry = _only(r"^ +uint32_t (updated_inline\d+)_ci_shapes\[3\] = \{16, 4, 5120\};$", layers)
        updated = geometry[1]
        value = _only(rf"^ +const Tensor& {updated} = alloc_\d+\.get_ref\(0\);$", layers)
        replace = value[0].split(" = ", 1)[0] + f" = resident_aux == 1 ? {ref('engram_x')} : " + value[0].split(" = ", 1)[1]
        layers = layers.replace(value[0], replace, 1)
        taps = _only(r"^        Tensor taps__phi_v\d+ = ext_norm;$", layers)
        layers = layers[:taps.start()] + "        if (resident_aux == 1) return;\n" + layers[taps.start():]
        index = _only(r"^        int64_t index_source_inline\d+ = ", layers)
        next_x = f"resident_carry_view({ref('carry_x')}, {layer_var} + 1)"
        next_pre = f"resident_carry_view({ref('carry_pre')}, {layer_var} + 1)"
        after_tap = f"""        if (resident_aux == 2) {{
            {carry['x'][0]} = {next_x};
            {carry['pre'][0]} = {next_pre};
            continue;
        }}
"""
        layers = layers[:index.start()] + after_tap + layers[index.start():]

    scalar_start = _only(r"^    // Scalar params$", top).start()
    top = top[:scalar_start] + scalar_declarations + top[scalar_start:]
    expected = _only(r"\.expected_arg_count = (\d+),", top)
    if int(expected[1]) != len(external) + 27:
        raise ValueError("Unrecognized scalar ABI")
    top = top.replace(expected[0], f".expected_arg_count = {len(external) + len(persistent) + 31 + full_target},", 1)
    helper = """
static Tensor resident_carry_view(const Tensor &bank, uint32_t slot) {
    const uint64_t offset = bank.start_offset + static_cast<uint64_t>(slot) * bank.strides[0];
    const uint64_t address = bank.buffer.addr + offset * get_element_size(bank.dtype);
    return simpler::hbg::make_tensor_external(
        reinterpret_cast<void *>(address), bank.shapes + 1, bank.ndims - 1, bank.dtype);
}

"""
    top = top.replace('extern "C" {', helper + 'extern "C" {', 1)
    loop = f"    for (int64_t {layer_var} = resident_begin; {layer_var} < resident_end; ++{layer_var}) {{"
    # Retain the stock last-publication fence even when the LM tail is deferred.
    last_send = _only(r"^    Tensor output_inline\d+ = z_inline\d+;$", end)
    source = top + loop + layers + end[:last_send.start()] + "    if (!resident_finish) return;\n\n" + end[last_send.start():]
    layout = {
        "full_target": full_target,
        "tensors": [name[4:] for name, _ in external[:-len(STOCK_WINDOWS)]],
        "windows": _parse_windows(host),
        "persistent": [asdict(entry) for entry in persistent],
    }
    return source, layout


def build(artifact, output, *, full_target=False):
    """Build only the stock rank orchestration on CPU and reuse its prelinked InCore functions."""
    from pypto.jit._artifact_manifest import BuildKind
    from pypto.runtime._prebuilt import read_prebuilt
    from simpler.task_interface import ArgDirection, ChipCallable, CoreCallable
    from simpler_setup.kernel_compiler import KernelCompiler
    import ctypes

    artifact, output = Path(artifact), Path(output)
    chip = artifact / "next_levels" / "dspark_cycle_rank"
    source = (chip / "orchestration" / "dspark_cycle_rank.cpp").read_text()
    host = (artifact / "orchestration" / "host_orch.py").read_text()
    new_source, layout = partition(source, host, full_target=full_target)
    output.mkdir(exist_ok=True, parents=True)
    path = output / "resident_stock_phase.cpp"
    path.write_text(new_source)
    record = read_prebuilt(artifact, "a5", BuildKind.DISTRIBUTED)["dspark_cycle_rank"]
    orchestration = record["orchestration"]
    signatures = [getattr(ArgDirection, v) for v in orchestration["signature"]]
    assert len(signatures) == len(layout["tensors"]) + len(layout["windows"])
    children = [
        (entry["func_id"], CoreCallable.build(signature=[getattr(ArgDirection, v) for v in entry["signature"]],
                                              binary=entry["binary"]))
        for entry in record["kernels"]
    ]
    compiler = KernelCompiler("a5")
    binary = compiler.compile_orchestration("percounter", str(path))
    result = ChipCallable.build(signature=signatures + [ArgDirection.INOUT] * len(layout["persistent"]),
                                func_name=orchestration["function_name"], binary=binary, children=children)
    (output / "stock-phase.bin").write_bytes(ctypes.string_at(int(result.buffer_ptr()), int(result.buffer_size())))
    (output / "layout.json").write_text(json.dumps(layout, indent=2))
