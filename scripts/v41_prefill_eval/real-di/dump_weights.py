# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Capture V4.1 checkpoint input banks from DeepInfer without modifying the model."""

import json
import os
import traceback
from pathlib import Path

import torch


def dump_weights(model, out_dir, rank):
    """Write a CPU tensor dict using unblocked PyPTO logical shapes. Do not export vocab or routed experts."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / f"weights{rank}"
    info = dict(
        rank=int(rank),
        representative=20,
        kv_sources=[2, 8, 14, 20],
        index_sources=[2, 8, 14, 20, 24, 28, 32, 36],
        tensors={},
        exceptions={},
        layout="logical tensors before PyPTO NZ/MX packing, no leading rank axis",
    )
    try:
        with torch.no_grad():
            bank = _collect(model, info)
        tmp = stem.with_suffix(".pt.tmp")
        torch.save(bank, tmp)
        tmp.replace(stem.with_suffix(".pt"))
        print(
            f"DeepInfer weight dump rank {rank}: {len(bank)} tensors, {len(info['exceptions'])} omissions",
            flush=True,
        )
        del bank
        stem.with_suffix(".json").write_text(json.dumps(info, indent=2))
        if os.environ.get("DI_CAPTURE_LAYER_BANKS", "1") == "1":
            stem.mkdir(exist_ok=True)
            missing = {}
            for i in range(40):
                report = dict(
                    kv_sources=info["kv_sources"],
                    index_sources=info["index_sources"],
                    tensors={},
                    exceptions={},
                )
                with torch.no_grad():
                    layer = _collect(model, report, i, True)
                if report["exceptions"]:
                    missing[str(i)] = report["exceptions"]
                tmp = stem / f"layer{i}.pt.tmp"
                torch.save(layer, tmp)
                tmp.replace(stem / f"layer{i}.pt")
                if i == 0:
                    info["per_layer_tensors"] = report["tensors"]
                del layer
            info["per_layer_exceptions"] = missing
            info["layer_count"] = 40
            print(f"DeepInfer layer dump rank {rank}: all 40 layers complete", flush=True)
    except Exception:
        info["error"] = traceback.format_exc()
        print(f"DeepInfer weight dump rank {rank} failed: {info['error']}", flush=True)
        raise
    finally:
        stem.with_suffix(".json").write_text(json.dumps(info, indent=2))


def _collect(model, info, layer_idx=20, per_layer=False):
    root = model
    for _ in range(5):
        if hasattr(root, "layers"):
            break
        if hasattr(root, "model"):
            model, root = root, root.model
        else:
            root = root.module
    layers = root.layers
    d = layers[layer_idx]
    a = d.self_attn
    info.update(layers=len(layers), model_type=type(model).__name__, root_type=type(root).__name__)
    data = {}
    fp8 = torch.float8_e4m3fn
    bf16 = torch.bfloat16
    fp32 = torch.float32
    sf8 = getattr(torch, "float8_e8m0fnu", torch.uint8)
    sources = info["kv_sources"]
    idx = info["index_sources"]

    def cpu(t):
        t = t.detach()
        try:
            return t.cpu().contiguous()
        except Exception:
            if t.element_size() == 1:
                return t.view(torch.uint8).cpu().contiguous().view(t.dtype)
            raise

    def put(name, get, shape=None, dtype=None):
        try:
            t = cpu(get())
            if shape is not None:
                t = t.reshape(shape)
            if dtype is not None and t.dtype != dtype:
                if t.element_size() == 1 and dtype in (sf8, fp8):
                    t = t.view(dtype)
                else:
                    t = t.to(dtype)
            if t.untyped_storage().nbytes() != t.numel() * t.element_size():
                t = t.clone()
            data[name] = t
            info["tensors"][name] = {"shape": list(t.shape), "dtype": str(t.dtype)}
        except Exception as exc:
            info["exceptions"][name] = f"{type(exc).__name__}: {exc}"
            raise RuntimeError(f"Failed to export weight {name} from layer {layer_idx}") from exc

    def scale(w):
        # DeepGEMM A5 packs adjacent E8M0 exponents in int16. The tensor is column-major.
        s = cpu(w.sf)
        if s.dtype in (torch.int16, torch.int32, torch.uint8, sf8):
            return s.view(torch.uint8).view(sf8)
        if s.is_floating_point() and sf8 != torch.uint8:
            return s.to(sf8)
        raise ValueError(str(s.dtype))

    def stack(items):
        return torch.stack([cpu(v) for v in items])

    def kv_source(attn):
        return attn.q_a_kv_swa_proj.weight if attn.fuse_kv_swa else attn.kv_swa_proj.weight

    def qrows(attn):
        return attn.q_b_proj.weight

    def iqk(i):
        return layers[i].self_attn.index_attn.index_k_module

    def compressed(i):
        x = layers[i].self_attn
        if x.shared_hidden_kv_proj is not None:
            return x.shared_hidden_kv_proj.weight
        return x.current_hidden_proj.weight

    def from_each(i_list, fn):
        return stack(fn(i) for i in i_list)

    def query_s(i):
        return scale(qrows(layers[i].self_attn))[32768:].t()

    put("wq_a", lambda: cpu(a.q_a_kv_swa_proj.weight)[:1280].t(), (1, 5120, 1280), fp8)
    put("wq_a_scale", lambda: scale(a.q_a_kv_swa_proj.weight)[:1280].t(), (160, 1280), sf8)
    put("wq_b", lambda: cpu(qrows(a))[:32768].t(), (1, 1280, 32768), fp8)
    put("wq_b_scale", lambda: scale(qrows(a))[:32768].t(), (40, 32768), sf8)
    if not per_layer:
        put(
            "wkv",
            lambda: from_each(range(40), lambda i: cpu(kv_source(layers[i].self_attn)[-512:]).t()),
            (40, 5120, 512),
            fp8,
        )
    put("wkv_scale", lambda: scale(kv_source(a))[-512:].t(), (160, 512), sf8)
    for name, fn, size, dtype in [
        ("attn_norm_weight", lambda: d.attn_layernorm.weight, 5120, bf16),
        ("ffn_norm_weight", lambda: d.ffn_layernorm.weight, 5120, bf16),
        ("q_norm_weight", lambda: a.q_a_norm.weight, 1280, bf16),
        ("kv_norm_weight", lambda: a.kv_swa_norm.weight, 512, bf16),
        ("attn_sink", lambda: a.attn_sink_params, 64, fp32),
        ("final_norm_weight", lambda: root.output_norm.weight, 5120, bf16),
        ("correction_bias", lambda: d.mlp.e_score_correction_bias, 384, fp32),
    ]:
        put(name, fn, (size,), dtype)
    put("gate_weight", lambda: d.mlp.gate.weight, (384, 5120), bf16)
    for role in ("attn", "ffn"):
        key = "hc_" + role
        put(key + "_fn", lambda: getattr(d, key + "_fn"), (24, 20480), fp32)
        put(key + "_base", lambda: getattr(d, key), (24,), fp32)
        put(key + "_scale", lambda: getattr(d, key + "_scale"), (3,), fp32)
    put("wo_a", lambda: a.wv_weight, (8, 1024, 4096), fp8)
    put(
        "wo_a_scale",
        lambda: scale(a.wv_weight).contiguous().view(torch.int16).transpose(-1, -2),
        (8, 64, 1024),
        torch.int16,
    )
    put("wo_b", lambda: a.out_proj.weight, (1, 5120, 8192), fp8)
    put(
        "wo_b_scale",
        lambda: scale(a.out_proj.weight).contiguous().view(torch.int16).t(),
        (128, 5120),
        torch.int16,
    )
    if per_layer:
        return data
    put(
        "c2a_compressor_wgate",
        lambda: from_each(sources[:3], lambda i: cpu(compressed(i))[:512].t()),
        (3, 5120, 512),
        bf16,
    )
    put(
        "c2a_compressor_wkv",
        lambda: from_each(sources[:3], lambda i: cpu(compressed(i))[512:1024].t()),
        (3, 5120, 512),
        bf16,
    )
    put("c1a_compressor_wkv", lambda: cpu(compressed(20))[:512].t(), (5120, 512), bf16)
    put(
        "compressor_norm_weight",
        lambda: from_each(sources, lambda i: layers[i].self_attn.PackedWkv.norm.weight),
        (4 * 512,),
        bf16,
    )
    # Reindex layers share L20 index K and have no local K projection.
    put(
        "index_wk",
        lambda: from_each(idx, lambda i: cpu(iqk(min(i, 20)).linear.weight).t()),
        (8, 512, 128),
        bf16,
    )
    put("index_norm_weight", lambda: from_each(idx, lambda i: iqk(min(i, 20)).norm.weight), (8 * 128,), bf16)
    put(
        "index_wq_b",
        lambda: from_each(idx, lambda i: cpu(qrows(layers[i].self_attn)[32768:]).t()),
        (8, 1280, 4096),
        fp8,
    )
    put("index_wq_b_scale", lambda: from_each(idx, query_s), (8 * 40, 4096), sf8)
    put(
        "index_weights_proj",
        lambda: from_each(idx, lambda i: cpu(layers[i].self_attn.current_hidden_proj.weight)[-32:].t()),
        (8, 5120, 32),
        bf16,
    )
    mtp = getattr(model, "MTP_module", None)
    if mtp is None:
        raise ValueError("The 4K capture must supply the draft weights")
    if mtp is not None:
        put("draft_main_proj_weight", lambda: mtp.projection.weight, None, fp8)
        put("draft_main_proj_scale", lambda: scale(mtp.projection.weight).t(), None, sf8)
        put("draft_main_norm_weight", lambda: mtp.projection_norm.weight, (5120,), bf16)
        put(
            "draft_wkv",
            lambda: cpu(mtp.main_kv_proj.weight).view(3, 512, 5120).transpose(-1, -2),
            (3, 5120, 512),
            fp8,
        )
        put(
            "draft_wkv_scale",
            lambda: scale(mtp.main_kv_proj.weight).view(3, 512, 160).transpose(-1, -2),
            (3, 160, 512),
            sf8,
        )
        put(
            "draft_kv_norm_weight",
            lambda: stack(x.self_attn.kv_norm.weight for x in mtp.layers),
            (3, 512),
            bf16,
        )
    return data
