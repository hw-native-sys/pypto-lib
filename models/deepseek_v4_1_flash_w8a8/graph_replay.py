# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Generate controlled Torch references and validate full A3 EP16 dispatches."""

import argparse
import dataclasses
import json
import math
import os
import tempfile
from pathlib import Path

import config as C
import torch
from golden.runner import _rank_start, _reload_from_dir, normalize_config
from pypto.ir import DistributedCompiledProgram, DistributedConfig

# Prefill separates the source/layer and page axes. Decode views them as one pool.
POOLS = {
    "window_cache": "window_cache_pool",
    "window_scales": "window_cache_scale_pool",
    "compressed_cache": "compressed_cache_pool",
    "compressed_scales": "compressed_cache_scale_pool",
    "index_cache": "index_cache_pool",
    "index_scales": "index_cache_scale_pool",
    "state_cache": "state_cache_pool",
}

# Dynamic extents for one short request per DP rank. NZ weights already
# have their physical shape in distributed_meta.json.
EXTENTS = {
    "embedding": (16,),
    "target_embedding_weight": (129280,),
    "draft_embedding_weight": (129280,),
    "freqs_cos": (256,),
    "freqs_sin": (256,),
    "query_start_loc": (2,),
    "state_block_table": (1,),
    "tap_row_indices": (16,),
    "pool_block_ids": (1,),
    "window_cache": (2,),
    "window_scales": (2,),
    "window_table": (1,),
    "compressed_cache": (4, 1),
    "compressed_scales": (4, 1),
    "index_cache": (4, 1),
    "index_scales": (4, 1),
    "state_cache": (1,),
    "window_cache_pool": (80,),
    "window_cache_scale_pool": (80,),
    "compressed_cache_pool": (4,),
    "compressed_cache_scale_pool": (4,),
    "index_cache_pool": (4,),
    "index_cache_scale_pool": (4,),
    "state_cache_pool": (3,),
    "state_tokens": (1,),
    "state_meta": (1,),
    "draft_cache_flat": (1152,),
}


# Uniform columns give the same analytic reference for TP4 and fused TP1.
DRAFT_WEIGHTS = {
    "wq_a": 1 / 5120,
    "wkv": 1 / 5120,
    "wq_b": 1,
    "wq_b_scale": 1 / 1280,
    "wo_a": 1 / 4096,
    "wo_b": 1 / (8 * 8192),
    "attn_sink": -100,
    "routed_w1": 1,
    "routed_w2": 1,
    "routed_w3": 1,
    "routed_w1_scale": 1 / 5120,
    "routed_w2_scale": 1 / (8 * 2304),
    "routed_w3_scale": 1 / 5120,
}


def runtime_config(ids, stage):
    config = normalize_config(
        dict(
            backend_type="a2a3",
            execution_mode=False,
            distributed_config=DistributedConfig(device_ids=ids, num_sub_workers=0),
        )
    )
    if stage == "drafter":
        return config
    heaps = (4, 4, 4, 2) if stage == "prefill" else (2, 2, 1, 0.5)
    return dataclasses.replace(config, ring_heap=tuple(int(g * 2**30) for g in heaps), ring_dep_pool=131072)


def prepare(stage, root):
    import pypto.language as pl
    from pypto.runtime.distributed_runner import _assemble_chip_callables

    kwargs = {"execute_layers": 1}
    if stage == "prefill":
        from prefill_fwd import l3_prefill_fwd as entry

        kwargs["sample_dp_mask"] = (1 << C.EP_SIZE) - 1
    elif stage == "drafter":
        from dspark_drafter import l3_drafter as entry

        kwargs["execute_layers"] = pl.RUNTIME
    elif stage == "dspark":
        from decode_fwd_dspark import l3_decode_fwd_dspark as entry

        kwargs = {}
    elif stage == "decode":
        from decode_fwd import l3_decode_fwd as entry
    else:
        from decode_fwd import l3_device_step as entry
    compiled = entry.compile(config=runtime_config(list(range(C.EP_SIZE)), stage), **kwargs)
    path = Path(compiled.output_dir).resolve()
    _assemble_chip_callables(DistributedCompiledProgram.from_dir(path))
    (root / stage).write_text(str(path))
    if stage == "drafter":
        build_drafter(root, parameters(path))
    print(f"{stage}: BINARY READY (no numerical validation)")


def parameters(path):
    return {
        p["name"].split("__ssa")[0]: p
        for p in json.loads((path / "distributed_meta.json").read_text())["params"]
    }


def dtype_of(p):
    return torch.float32 if p["dtype"] == "fp32" else getattr(torch, p["dtype"])


def build_drafter(dst, params):
    """Generate nonzero projections and three routed expert layers on CPU."""
    from gemm import golden_activation_int8
    from hc import golden_hc_collapse, golden_hc_post, golden_mhc_mixes
    from rmsnorm import golden_rms_norm_tiled

    for sub in ("in", "out"):
        (dst / sub).mkdir(exist_ok=True, parents=True)
    h = 5120
    n = 5
    t = {}
    for key, p in params.items():
        dtype = dtype_of(p)
        v = {
            **DRAFT_WEIGHTS,
            "token_rope_cos": 1,
            "window_slots": -1,
            "window_indices": -1,
            "logit_row_indices": -1,
            "moe_num_tokens": n,
            "attention_num_tokens": n,
            "execute_layers": 1,
        }.get(key, int(key.endswith("norm_weight")))
        x = torch.full(p["shape"] or [], v, dtype=dtype)
        if key == "correction_bias":
            for r in range(16):
                x[r].view(3, 128)[:, [0, 8, 16]] = torch.tensor([3.0, 2.0, 1.0])
        if key == "window_slots":
            x[:, :n] = torch.arange(n)
        if key == "window_indices":
            x[:, :n, :n] = torch.arange(n)
        if key == "logit_row_indices":
            x[::4, :n] = torch.arange(n)
        if key == "pre_mix":
            x[:, :n] = 0.25
        if key == "x_hc":
            x[:, :n] = 1
            for j in range(n):
                x[:, j, :, j] = 4
        if key == "lm_head_weight":
            for j in range(n):
                x[j % 4 :: 4, j + 1, j] = 1
        if p["direction"] != "Out":
            torch.save(x, dst / "in" / f"{key}.pt")
        if p["direction"] != "In":
            t[key] = x
        del x
    hidden = t["x_hc"][0, :n].clone()
    for layer in range(3):
        for phase in ("attn", "ffn"):
            pre, post, mix = golden_mhc_mixes(hidden, torch.zeros(24, 4 * h), torch.zeros(3), torch.zeros(24))
            if phase == "attn":
                # All projections are constant down each column. KV RMSNorm rounds to one;
                # identical values with a masked sink produce the mean at every head.
                t["draft_cache"][:, layer, :n] = 1
                y = torch.full((n, h), 0.125)
            else:
                norm = golden_rms_norm_tiled(golden_hc_collapse(hidden, pre).bfloat16(), torch.ones(h))
                rounded = golden_activation_int8(norm).float()
                dot = (
                    (rounded.mean(1, keepdim=True) * norm.float().abs().amax(-1, keepdim=True) / 127)
                    .bfloat16()
                    .float()
                )
                # Three equal logits, route scale 1.5. Uniform down matrix averages the intermediate width.
                expert = (torch.nn.functional.silu(dot) * dot * 0.5).bfloat16().float() / 8
                y = (expert * 3).bfloat16().float().expand(-1, h)
            hidden = golden_hc_post(y, hidden, post, mix)
    t["x_hc"][:, :n] = hidden
    # The FFN projects the whole capacity, including inactive rows, in multi-row mode.
    t["pre_mix"][:] = torch.sigmoid(torch.zeros(1)) + C.FLASH.hc_eps
    t["pre_mix"][:, :n] = pre
    collapsed = golden_hc_collapse(hidden, pre).bfloat16()
    t["draft_hidden"][:, :n] = collapsed
    norm = golden_rms_norm_tiled(collapsed, torch.ones(h))
    for j in range(n):
        t["logits"][::4, :n, (j % 4) * 32320 + j + 1] = norm[:, j].float()
    t["sampled_ids"][:, :, 0] = t["logits"].argmax(-1).int()
    for k, v in t.items():
        torch.save(v, dst / "out" / f"{k}.pt")


def check_drafter(root, path, params, config):
    from dspark_drafter import l3_drafter
    from golden import ScalarSpec, TensorSpec, run

    def exact(actual, expected, **kwargs):
        return torch.equal(actual, expected), "Sampled token IDs must match exactly"

    specs = [
        ScalarSpec(key, torch.int32, 1, compile_runtime=True)
        if key == "execute_layers"
        else TensorSpec(key, p["shape"], dtype_of(p))
        for key, p in params.items()
    ]
    result = run(
        l3_drafter,
        specs,
        golden_data=str(root),
        config=config,
        runtime_dir=str(path),
        rtol=0.01,
        atol=0.003,
        compare_fn={"sampled_ids": exact},
    )
    if not result.passed:
        raise RuntimeError(result.error or "Drafter validation failed")


def buffers(params, root, weights=None):
    """Keep each mapping visible across fork without an extra shared-memory copy."""
    tensors = {}
    with tempfile.NamedTemporaryFile(dir=root) as zeros:
        for key, p in params.items():
            sizes = EXTENTS.get(key, (16,))
            if key in ("c1a_index_block_table", "c2a_index_block_table"):
                sizes = (1, 1)
            extents = iter(sizes)
            shape = [n if n > 0 else next(extents) for n in p["shape"]]
            # Reuse the large immutable matrices across both device steps.
            if weights is not None and key in weights:
                tensors[key] = weights[key]
                if (
                    list(tensors[key].shape) != shape
                    or tensors[key].dtype != dtype_of(p)
                    or p["direction"] != "In"
                ):
                    raise ValueError(f"Decode and step disagree on {key}")
                continue
            # The three read-only routed matrices have identical storage size
            # and zero contents. Reuse a single sparse backing file.
            with tempfile.NamedTemporaryFile(dir=root) as file:
                shared_zero = key in ("routed_w1", "routed_w2", "routed_w3") and p["direction"] == "In"
                tensors[key] = torch.from_file(
                    zeros.name if shared_zero else file.name,
                    shared=True,
                    size=math.prod(shape),
                    dtype=dtype_of(p),
                ).view(shape)
            if weights is not None and p["direction"] == "In" and tensors[key].nbytes >= 10 * 1024**2:
                weights[key] = tensors[key]
    return tensors


def init_target(t, stage, carry):
    """Preserve the residual, publish unit KV vectors and select vocabulary row 7."""
    pf = stage == "prefill"
    ds = stage == "dspark"
    step = stage in ("step1", "step2")
    n = 16
    pos = n + int(stage[-1]) if step else n
    h = 5120
    for k, v in t.items():
        if k.endswith("norm_weight") or k in ("freqs_cos", "sampling_top_ps", "wkv_scale"):
            v.fill_(1)
        if k in (
            "tap_row_indices",
            "sampling_top_ks",
            "logit_rows",
            "logit_row_indices",
            "window_indices",
            "window_slots",
            "position_ids",
            "c2a_compressed_slots",
            "c1a_compressed_slots",
            "token_to_req_indices",
            "identity_rows",
            "replay_rows",
        ):
            v.fill_(-1)
    t["correction_bias"].view(16, 40, 384)[:, :, :6] = torch.arange(6, 0, -1).float()
    # NZ folds ranks and layers into one axis. Select input channel 0 in every output tile.
    wkv = t["wkv"]
    block = 16 if ds else 32
    if wkv.shape != (16 * 40, 512 // block, h // 16, 16, block):
        raise ValueError(f"Unexpected packed WKV shape: {tuple(wkv.shape)}")
    wkv[:, :, 0, 0, :] = 1
    t["lm_head_weight"][:, 7, 0] = 1
    emb = torch.ones(h)
    emb[0] = 4
    if pf:
        t["embedding"][:] = emb
        t["engram_inverse"][:, 0] = 1
        t["layer_range"][:, 1] = 40
        t["counts"][:] = n
        t["logit_rows"][:, 0] = n - 1
        t["initial_pre"][:, :, 0] = 1
        for k in ("identity_rows", "replay_rows", "position_ids", "window_slots"):
            t[k][..., :n] = torch.arange(n)
        t["token_to_req_indices"][..., :n] = 0
        t["query_start_loc"][..., 1] = n
        for i in range(n):
            t["window_indices"][..., i, : i + 1] = torch.arange(i + 1)
            t["c1a_compressed_slots"][:, i] = i
            if i % 2:
                t["c2a_compressed_slots"][:, i] = i // 2
    elif not ds:
        for k in ("attention_num_tokens", "moe_num_tokens"):
            t[k].fill_(1)
        t["x_hc"][:, 0] = emb
        t["pre_mix"][:, 0, 0] = 1
        t["logit_row_indices"][:, 0] = 0
        t["position_ids"][:, 0] = pos - int(step)
        t["window_slots"][:, 0] = pos
        t["window_indices"][:, 0, : pos + 1] = torch.arange(pos + 1)
        t["token_to_req_indices"][:, 0] = 0
        t["query_start_loc"][:, 1] = 1
        t["c1a_compressed_slots"][:, 0] = pos
        if pos % 2:
            t["c2a_compressed_slots"][:, 0] = pos // 2
        for key in POOLS.values():
            t[key].copy_(carry[key])
        if step:
            torch.testing.assert_close(t["position_ids"], carry["position_ids"])
            t["position_ids"].copy_(carry["position_ids"])
        # The input embedding is the same for every occurrence of the verified ID.
        torch.testing.assert_close(carry["ids"], torch.full((16,), 7, dtype=torch.int32))
    if ds:
        t["slot_ids"][:, 1] = -1
        t["generations"][:, 0] = 1
        t["can_speculate"][:, 0] = 1
        t["seed_payload"][:, 0, :14] = torch.tensor([1, 7, 1, 0, 128, 0, 0, 0, -1, 0, -1, 0, -1, 0])
        t["window_ring_lens"].fill_(1)
        t["propose_num_tokens"].fill_(5)
        t["moe_num_tokens"].fill_(6)
        t["attention_num_tokens"].fill_(6)
        t["engram_primes"].fill_(17)
        t["engram_multipliers"].fill_(1)
        for k in ("target_embedding_weight", "draft_embedding_weight"):
            t[k][:, [7, 128799]] = emb.bfloat16()
        t["draft_lm_head_weight"][:, 7, 0] = 1
        t["draft_correction_bias"].view(16, 3, 128)[:, :, [0, 8, 16]] = torch.tensor([3.0, 2.0, 1.0])
        for k, v in DRAFT_WEIGHTS.items():
            t["draft_" + k].fill_(v)
        t["ctx_main_norm"].fill_(1)
        t["ctx_main_proj"].fill_(1 / 15360)
        t["ctx_wkv"].fill_(1 / h)
    return n if pf else pos + 1


def check_caches(actual, live):
    from quant import quantize_mxfp4_cache, quantize_mxfp8_cache

    # Identical positive KV channels normalize to one. Zero compressed projections
    # still publish the quantizer's minimum scales at every committed slot.
    def check(name, data):
        expected = torch.zeros_like(actual[name])
        if name.startswith("window"):
            expected[:, ::2, :live] = data
        else:
            expected[:, :3, : live // 2] = data
            expected[:, 3, :live] = data
        torch.testing.assert_close(actual[name], expected, rtol=0, atol=0)

    payload, scale = quantize_mxfp8_cache(torch.ones(1, 512).bfloat16())
    check("window_cache_pool", payload.view(torch.uint8))
    check("window_cache_scale_pool", scale)
    for prefix, width, group, fmt in (("compressed", 512, 16, "bf16"), ("index", 128, 32, "e8m0")):
        payload, scale = quantize_mxfp4_cache(torch.zeros(1, width), group, fmt, round_to_even=True)
        check(prefix + "_cache_pool", payload)
        check(prefix + "_cache_scale_pool", scale)
    torch.testing.assert_close(actual["state_cache_pool"], torch.zeros_like(actual["state_cache_pool"]))


def check_target(t, stage, live):
    from hc import golden_hc_collapse, golden_hc_post, golden_mhc_mixes
    from rmsnorm import golden_rms_norm_tiled

    hidden = torch.ones(1, 4, 5120)
    hidden[..., 0] = 4
    for _ in range(80):
        pre, post, mix = golden_mhc_mixes(hidden, torch.zeros(24, 20480), torch.zeros(3), torch.zeros(24))
        hidden = golden_hc_post(torch.zeros(1, 5120), hidden, post, mix)
    norm = golden_rms_norm_tiled(golden_hc_collapse(hidden, pre).bfloat16(), torch.ones(5120))
    logits = torch.zeros(16, 129280)
    logits[:, 7] = norm[0, 0]

    torch.testing.assert_close(t["logits"][:, 0], logits, rtol=0, atol=0)
    ids = t["sampled_ids"][:, 0, 0]
    torch.testing.assert_close(ids, logits.argmax(-1).int())
    carry = {dst: t[src].flatten(1, 2) if stage == "prefill" else t[dst] for src, dst in POOLS.items()}
    check_caches(carry, live)
    carry["ids"] = ids.clone()
    if stage != "prefill":
        positions = torch.full((16, 16), -1, dtype=torch.int32)
        positions[:, 0] = live - 1
        torch.testing.assert_close(t["position_ids"], positions)
        carry["position_ids"] = t["position_ids"]
    return carry


def run_dspark(prog, config, t):
    from pypto.runtime.comm_domain import DomainBufferSpec, DataType
    from pypto.runtime.distributed_runner import DistributedWorker

    keys = ("engram_scales", "engram_payload")
    with DistributedWorker(
        [prog], config=config, persistent=True, inherited_host_tensors=list(t.values())
    ) as worker:
        domain = worker.create_comm_domain(
            members=tuple(range(16)),
            buffers=[DomainBufferSpec(k, tuple(t[k].shape), DataType.UINT8) for k in keys],
            memory_source="host",
            workspace_engines=(),
            window_sources={k: [t[k]] * 16 for k in keys},
        )
        try:
            worker.run(prog, *(domain.tensor(k) if k in keys else v for k, v in t.items()), config=config)
        finally:
            domain.release()


def check_dspark(t):
    # Both heads have a single positive vocabulary projection and no Markov
    # correction. Greedy acceptance consumes all five drafts plus one bonus.
    for key, value in dict(
        active_widths=6, draft_ids=7, accepted_ids=7, accepted_counts=6, last_sampled=7
    ).items():
        torch.testing.assert_close(t[key][:, 0], torch.full_like(t[key][:, 0], value))
    torch.testing.assert_close(
        t["state_meta"][:, 0, :9],
        torch.tensor([1, 1, 6, 6, 0, 128, 7, 7, 7], dtype=torch.int32).expand(16, -1),
    )
    torch.testing.assert_close(t["state_tokens"][:, 0, :6], torch.full((16, 6), 7, dtype=torch.int64))
    cache = torch.zeros(16, 3, 384, 512, dtype=torch.bfloat16)
    cache[:, :, :6] = 1
    torch.testing.assert_close(t["draft_cache_flat"], cache.flatten(1, 2), rtol=0, atol=0)
    check_caches(t, 6)


def dispatch(stage, root, ids, carry, weights):
    name = "step" if stage in ("step1", "step2") else stage
    path = Path((root / name).read_text())
    params = parameters(path)
    config = runtime_config(ids, name)
    if name == "drafter":
        return check_drafter(root, path, params, config)
    t = buffers(params, root, weights if name in ("decode", "step") else None)
    live = init_target(t, stage, carry)
    prog = _reload_from_dir(path, config)
    with _rank_start(prog, config):
        if name == "dspark":
            run_dspark(prog, config, t)
            return check_dspark(t)
        prog(*t.values(), config=config)
    return check_target(t, stage, live)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case", choices=("prefill", "decode", "step", "chain", "drafter", "dspark"), required=True
    )
    parser.add_argument("--work-dir", type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--prepare", action="store_true")
    group.add_argument("-d", "--device")
    args = parser.parse_args()
    stage = args.case
    ds = stage == "dspark"
    draft = stage == "drafter"
    C.configure(
        tp=4 if draft else 1,
        input_dtype="BF16" if draft or ds else "I8",
        decode_capacity=16,
        capture_decode_taps=ds,
        engram_storage="device" if ds else "host",
    )
    root = args.work_dir.resolve()
    root.mkdir(exist_ok=True, parents=True)
    # SimPler owns its temporary communication files until the worker closes.
    tempfile.tempdir = str(root)
    os.environ["TMPDIR"] = str(root)
    torch.set_num_threads(1)
    if args.prepare:
        if stage == "chain":
            parser.error("Prepare prefill, decode and step individually")
        return prepare(stage, root)
    ids = [int(i) for i in args.device.split(",")]
    if len(ids) != C.EP_SIZE or len(set(ids)) != C.EP_SIZE or min(ids) < 0:
        parser.error("Provide 16 distinct allocated device IDs")
    if stage not in ("chain", "drafter", "dspark"):
        parser.error("Use chain for prefill, decode and two device steps")
    carry = None
    weights = {}
    for case in ("prefill", "decode", "step1", "step2") if stage == "chain" else (stage,):
        carry = dispatch(case, root, ids, carry, weights)
        print(f"{case}: PASS", flush=True)


if __name__ == "__main__":
    main()
