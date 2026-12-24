# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: no-sim
"""Run the shared V4.1 HC operators and golden checks with PD6 sizes."""

from models.deepseek_v4_1_flash.hc import (
    build_decode_attention_hc_specs as build_decode_attention_hc_specs,
    decode_attention_fixture_inputs as decode_attention_fixture_inputs,
    golden_decode_attention_hc as golden_decode_attention_hc,
    golden_hc_collapse as golden_hc_collapse,
    golden_hc_head_norm as golden_hc_head_norm,
    golden_hc_mixes as golden_hc_mixes,
    golden_hc_norm as golden_hc_norm,
    golden_hc_post as golden_hc_post,
    golden_mega_mhc as golden_mega_mhc,
    hc_capture as hc_capture,
    hc_head_norm as hc_head_norm,
    hc_head_norm_store as hc_head_norm_store,
    hc_post as hc_post,
    hc_pre as hc_pre,
    make_hc_inputs as make_hc_inputs,
    mega_mhc as mega_mhc,
    mega_mhc_moe as mega_mhc_moe,
)


if __name__ == "__main__":
    import argparse
    from models.deepseek_v4_1_flash.hc import (
        build_l2_hc_head_norm_specs,
        build_l2_hc_post_specs,
        build_l2_hc_pre_specs,
        build_l2_mega_mhc_moe_specs,
        build_l2_mega_mhc_specs,
        compare_mega_mhc_moe_workspace,
        compare_mega_mhc_payload,
        compare_mega_mhc_scales,
        golden_l2_hc_head_norm,
        golden_l2_hc_post,
        golden_l2_hc_pre,
        golden_l2_mega_mhc,
        golden_l2_mega_mhc_moe,
        l2_hc_head_norm,
        l2_hc_post,
        l2_hc_pre,
        l2_mega_mhc,
        l2_mega_mhc_moe,
    )

    from golden import ratio_allclose, run

    parser = argparse.ArgumentParser(description="DeepSeek V4.1 MegaMHC, HC pre, post, and head validation")
    parser.add_argument("-p", "--platform", dest="backend_type", choices=["a5"], default="a5")
    parser.add_argument("--sim", dest="execution_mode", action="store_true")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--sequence", type=int, default=None)
    parser.add_argument("--op", choices=["megamhc", "pre", "post", "head", "all"], default="all")
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--save-data", action="store_true")
    parser.add_argument("--golden-data")
    parser.add_argument("--runtime-dir")
    parser.add_argument("--enable-chip-swimlane", type=int, choices=[1, 2, 3, 4], default=0)
    args = parser.parse_args()
    explicit_shape = args.batch is not None or args.sequence is not None
    args.batch = 33 if args.batch is None else args.batch
    args.sequence = 1 if args.sequence is None else args.sequence
    if args.op == "all" and (args.golden_data or args.runtime_dir):
        parser.error("replay requires selecting one --op")
    cases = [
        ("megamhc", l2_mega_mhc, build_l2_mega_mhc_specs, golden_l2_mega_mhc),
        ("pre", l2_hc_pre, build_l2_hc_pre_specs, golden_l2_hc_pre),
        ("post", l2_hc_post, build_l2_hc_post_specs, golden_l2_hc_post),
        ("head", l2_hc_head_norm, build_l2_hc_head_norm_specs, golden_l2_hc_head_norm),
    ]
    failures = []
    for name, fn, build_specs, golden_fn in cases:
        if args.op == "all" and name == "head":
            print("[HC] head: skipped in default MegaMHC/pre/post suite; use --op head.", flush=True)
            continue
        if args.op != "all" and args.op != name:
            continue
        print(f"[HC] {name}", flush=True)
        if name == "megamhc":
            mix_compare = ratio_allclose(atol=2.5e-5, rtol=5e-3)
            compare_fn = {
                "next_residual": ratio_allclose(atol=5e-4, rtol=8e-3, max_error_ratio=1e-3),
                "next_pre_mix": mix_compare,
                "next_post_mix": mix_compare,
                "next_residual_mix": mix_compare,
                "normalized": ratio_allclose(atol=0.015, rtol=0.015),
                "payload": compare_mega_mhc_payload,
                "scales": compare_mega_mhc_scales,
            }
        elif name == "pre":
            compare_fn = {
                "pre_mix": ratio_allclose(atol=2.5e-5, rtol=5e-3),
                "post_mix": ratio_allclose(atol=2.5e-5, rtol=5e-3),
                "residual_mix": ratio_allclose(atol=2.5e-5, rtol=5e-3),
            }
            compare_fn["output"] = ratio_allclose(atol=1e-4, rtol=1.0 / 128)
            compare_fn["payload"] = compare_mega_mhc_payload
            compare_fn["scales"] = compare_mega_mhc_scales
        elif name == "post":
            compare_fn = {"output": ratio_allclose(atol=1e-4, rtol=1.0 / 128)}
        else:
            compare_fn = {"output": ratio_allclose(atol=1e-4, rtol=1.0 / 128)}
        config = {"backend_type": args.backend_type, "execution_mode": args.execution_mode}
        config.update(device_id=args.device, enable_chip_swimlane=args.enable_chip_swimlane)
        shapes = [(args.batch, args.sequence)]
        if name == "head" and not explicit_shape and not args.golden_data and not args.runtime_dir:
            shapes = [(rows, 1) for rows in (8, 9, 33)]
        for batch, sequence in shapes:
            active_cases = (-1,)
            if name == "megamhc" and not explicit_shape and not args.golden_data and not args.runtime_dir:
                active_cases = (-1, 16)
            for active_rows in active_cases:
                label = f"rows={batch * sequence}" if active_rows < 0 else f"rows={active_rows}/{batch * sequence}"
                print(f"[HC] {name} {label}", flush=True)
                specs = (
                    build_specs(batch, sequence, active_rows=active_rows)
                    if name == "megamhc"
                    else build_specs(batch, sequence)
                )
                result = run(
                    a5_default_runtime="host_build_graph",
                    fn=fn,
                    specs=specs,
                    golden_fn=golden_fn,
                    config=config,
                    rtol=1e-3,
                    atol=1e-3,
                    compare_fn=compare_fn,
                    compile_only=args.compile_only,
                    save_data=args.save_data,
                    golden_data=args.golden_data,
                    runtime_dir=args.runtime_dir,
                )
                if not result.passed:
                    failures.append(f"{name}[{label}]: {result.error or 'validation failed'}")
                if args.compile_only:
                    break
        if name == "megamhc" and not explicit_shape and not args.golden_data and not args.runtime_dir:
            moe_active = 16
            print(f"[HC] megamhc_moe rows={moe_active}/{args.batch * args.sequence}", flush=True)
            moe_compare = {
                "next_residual": compare_fn["next_residual"],
                "next_pre_mix": compare_fn["next_pre_mix"],
                "next_post_mix": compare_fn["next_post_mix"],
                "next_residual_mix": compare_fn["next_residual_mix"],
                "normalized": compare_fn["normalized"],
                "moe_workspace": compare_mega_mhc_moe_workspace,
            }
            moe_result = run(
                a5_default_runtime="host_build_graph",
                fn=l2_mega_mhc_moe,
                specs=build_l2_mega_mhc_moe_specs(args.batch, args.sequence, active_rows=moe_active),
                golden_fn=golden_l2_mega_mhc_moe,
                config=config,
                rtol=1e-3,
                atol=1e-3,
                compare_fn=moe_compare,
                compile_only=args.compile_only,
                save_data=args.save_data,
            )
            if not moe_result.passed:
                failures.append(
                    f"megamhc_moe[rows={moe_active}/{args.batch * args.sequence}]: "
                    f"{moe_result.error or 'validation failed'}"
                )
    if failures:
        raise SystemExit("; ".join(failures))
