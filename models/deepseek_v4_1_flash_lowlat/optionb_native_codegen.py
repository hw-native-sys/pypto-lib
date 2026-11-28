# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Select verified stock InCore bodies for inclusion in the hard-MIX build."""

import argparse
from pathlib import Path

PHYSICAL = "get_block_idx()"
VECTOR = "2 * get_block_idx() + get_subblockid()"
GROUPS = {
    "engram": ("dsv41::aux", (
        ("engram_squares", "engram_key_squares", PHYSICAL, 24),
        ("engram_dot", "engram_dot", PHYSICAL, 24),
        ("engram_gate", "engram_gate", PHYSICAL, 24),
        ("engram_apply", "engram_apply", VECTOR, 64),
        ("engram_gate_1", "engram_gate_0", PHYSICAL, 24),
        ("engram_apply_1", "engram_apply_0", VECTOR, 64),
    )),
    "state": ("dsv41::aux", (
        ("cycle_embed", "embed_tokens", PHYSICAL, 6),
        ("cycle_identity", "embed_identity_mix", PHYSICAL, 1),
        ("cycle_tap", "target_hidden_tap", PHYSICAL, 6),
    )),
    "draft": ("optionb", (
        ("draft_gather", "draft_main_gather", PHYSICAL, 8),
        ("draft_rms", "draft_main_full_rms", PHYSICAL, 16),
        ("draft_embed", "embed_tokens", PHYSICAL, 5),
        ("draft_identity", "embed_identity_mix_0", PHYSICAL, 1),
    )),
}


def generate_includes(artifact, output):
    """Adapt the exact EP8 1c InCore bodies to physical hard-MIX lanes."""
    source = Path(artifact).resolve() / "next_levels" / "dspark_cycle_rank" / "kernels" / "aiv"
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    hc = (Path(__file__).parent / "kernels" / "hc_sinkhorn.cpp").read_text()
    token = "constexpr int RmsPanels = 20;"
    if hc.count(token) != 1:
        raise ValueError("The HC reducer no longer exposes the expected square-panel count")
    (output / "optionb_native_generated_hc_cached.hpp").write_text(
        hc.replace(token, "constexpr int RmsPanels = 32;")
    )
    prepare = (Path(__file__).parent / "kernels" / "dspark_prepare.cpp").read_text()
    first = prepare.index("    WindowRow indices, keys;")
    stmt = "    if (block == 0) {\n        WindowGM pos_out(key_positions);"
    last = prepare.index(stmt, first)
    window = prepare[first:last].replace("layer < TargetLayers", "layer < 1")
    prepare = prepare[:first] + "    if (block == 0) {\n" + window + prepare[last + len("    if (block == 0) {\n"):]
    (output / "optionb_native_generated_prepare.hpp").write_text(prepare)
    for group, (namespace, functions) in GROUPS.items():
        lines = ["#include <cstdint>", "#include <pto/pto-inst.hpp>",
                 '#include "tensor.h"', '#include "intrinsic.h"']
        for symbol, name, block, workers in functions:
            path = source / f"{name}.cpp"
            if "void kernel_entry(__gm__ int64_t* args)" not in path.read_text():
                raise ValueError(f"Unexpected stock InCore entry for {name}")
            lines.extend((f"#define get_block_idx(args) ({block})", f"#define get_block_num(args) {workers}",
                          f"namespace {namespace}::{symbol} {{", f"#define kernel_entry optionb_{symbol}",
                          f'#include "{path}"', "#undef kernel_entry", "}",
                          "#undef get_block_idx", "#undef get_block_num"))
        (output / f"optionb_native_generated_{group}.hpp").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    generate_includes(args.artifact, args.output)
