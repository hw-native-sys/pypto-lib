# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
import json
import time
from pathlib import Path

import torch

root = Path(__file__).resolve().parent.parent / "real-di"
tokens = int((Path(__file__).with_name("tokens")).read_text())
directory = root / f"real-{tokens}"
weights_directory = root / "real-4096"


def read(k):
    return torch.load(
        (weights_directory if k.startswith("weights") else directory) / (k + ".pt"),
        map_location="cpu",
        weights_only=True,
        mmap=True,
    )


def prefix_keys(embedding, prompt):
    """Independently project the last 127 prefix keys for the fixed 4K pair."""
    from checkpoint_io import read_checkpoint, root as checkpoint

    config = json.loads((checkpoint / "config.json").read_text())["text_config"]
    if not config.get("hc_shifted", True) or 0 in config["engram_layer_ids"]:
        raise ValueError("The first attention input must be the unmodified embedding")

    def normalize(x, key):
        gamma = read_checkpoint(key, torch.bfloat16).float()
        inv = torch.rsqrt(x.square().mean(-1, keepdim=True) + config["rms_norm_eps"])
        return (x * inv * gamma).bfloat16().float()

    ids = prompt[-4096 - 127 : -4096]
    x = normalize(embedding[ids].float(), "layers.0.attn_norm.weight").view(127, -1, 32)
    # Group-32 FP8 activations and block-32 checkpoint weights.
    step = torch.exp2(torch.ceil(torch.log2(x.abs().amax(-1, keepdim=True).clamp_min(1e-4) / 448)))
    quantized = (x / step).clamp(-448, 448).to(torch.float8_e4m3fn).float() * step
    weight = read_checkpoint("layers.0.attn.wkv.weight", torch.float8_e4m3fn).float()
    scale = read_checkpoint("layers.0.attn.wkv.scale", torch.float8_e8m0fnu).float()
    weight *= scale.repeat_interleave(32, 0).repeat_interleave(32, 1)
    projected = (quantized.flatten(1) @ weight.T).bfloat16().float()
    return normalize(projected, "layers.0.attn.kv_norm.weight")[:, :448]


def check_prefix(cache, expected):
    # Slot indices alone cannot detect a wraparound write by the suffix.
    # Compare all non-rotary channels after dequantizing the first layer.
    rows = cache["layers"][0]["window_cache"].reshape(128, 528)[1:]
    value = rows[:, :512].view(torch.float8_e4m3fn).float()
    scale = rows[:, 512:].view(torch.float8_e8m0fnu).float()
    keys = (value * scale.repeat_interleave(32, -1))[:, :448]
    minimum = float(torch.cosine_similarity(keys, expected, dim=1).min())
    if not minimum > 0.98:
        raise ValueError(f"Incorrect SWA prefix content, minimum cosine {minimum}")
    return minimum


@torch.no_grad()
def align(tensors, expected_weights):
    from dump_engram import engram_inputs
    from inject_engram import inject_engram
    from inject_kv import align_history
    from quant import pack_bf16_nz, pack_fp8_nz, pack_mx_b_scale

    start = time.monotonic()
    print("aligning input", flush=True)
    tensors["engram_ids"].copy_(engram_inputs(directory, 96014336))

    def put(target, k, x):
        if k in ("wq_a", "wq_b", "wkv", "index_wq_b", "draft_wkv"):
            z = pack_fp8_nz(x)
        elif k in (
            "c2a_compressor_wkv",
            "c2a_compressor_wgate",
            "c1a_compressor_wkv",
            "index_wk",
            "index_weights_proj",
            "lm_head_weight",
        ):
            z = pack_bf16_nz(x)
        elif k in (
            "wq_a_scale",
            "wq_b_scale",
            "wkv_scale",
            "index_wq_b_scale",
            "draft_wkv_scale",
            "draft_main_proj_scale",
        ):
            z = pack_mx_b_scale(x.view(-1, 40, 4096) if k == "index_wq_b_scale" else x)
        else:
            z = x
        assert target.dtype == z.dtype and target.numel() == z.numel(), (
            k,
            target.shape,
            z.shape,
            target.dtype,
            z.dtype,
        )
        dest = target.view(torch.uint8).flatten()
        src = z.contiguous().view(torch.uint8).flatten()
        dest.copy_(src)
        assert torch.equal(dest, src), k

    records = []
    from checkpoint_io import read_checkpoint

    embedding = read_checkpoint("embed.weight", torch.bfloat16)
    lm_head = read_checkpoint("head.weight", torch.bfloat16)
    from prompt_bank import check_suffix, identity, load_manifest, read_prompt

    manifest = load_manifest(root)
    natural = Path("accuracy-only").is_file()
    prefix = None
    for r in range(8):
        v = {k: t[r] for k, t in tensors.items()}
        src = read(f"input-{r}")
        index = 0 if natural else r
        prompt = read_prompt(root, manifest, index)
        check_suffix(src, prompt, tokens, identity(manifest, index))
        if tokens == 4096 and (prefix is None or index):
            prefix = prefix_keys(embedding, prompt)
        ids = src["input_ids"].reshape(-1).long()
        v["embedding_ids"].copy_(ids)
        v["embedding_weight"].copy_(embedding)
        assert torch.equal(v["embedding_weight"][ids], src["x"].reshape(tokens, 5120))
        if r == 0:
            put(v["lm_head_weight"], "lm_head_weight", lm_head.t())
        else:
            v["lm_head_weight"].copy_(tensors["lm_head_weight"][0])
        v["sampling_top_ps"].fill_(0.95)
        v["sampling_temperatures"].fill_(0.3)
        v["sampling_top_ks"].fill_(1024)
        assert bool((v["sampling_positions"] == 131072).all())
        inject_engram(tensors, weights_directory, r, source_rank=0)
        cache = read(f"kv{r}")
        h = align_history(v, cache)
        if prefix is not None:
            h["prefix_min_cosine"] = check_prefix(cache, prefix)
        assert not h["capture_errors"], h["capture_errors"]
        assert torch.equal(v["position_ids"][0].reshape(-1), src["positions"].reshape(-1))
        print("history ready", r, time.monotonic() - start, flush=True)
        if r == 0:
            keys = set(read("weights0/layer0")) - {"final_norm_weight"}
            base = read("weights0")
            external = {"engram_wkv", "engram_wkv_scale", "engram_weight", "lm_head_weight"}
            missing = {
                k
                for k in expected_weights - external - base.keys()
                if not k.startswith(("routed_w", "shared_w"))
            }
            if not expected_weights or missing:
                raise ValueError(f"Missing real weights: {sorted(missing)}")
            for k in base.keys() - keys:
                if k in v:
                    put(v[k], k, base[k])
            for i in range(40):
                layer = read(f"weights0/layer{i}")
                assert keys == set(layer) - {"final_norm_weight"}
                for k in keys:
                    put(v[k].view(40, -1)[i], k, layer[k])
            logical = base.get("draft_main_proj_scale")
            if logical is not None and "draft_main_proj_scale" in v:
                from quant import unpack_mx_b_scale

                restored = unpack_mx_b_scale(v["draft_main_proj_scale"])
                assert torch.equal(restored.view(torch.uint8), logical.contiguous().view(torch.uint8))
            common_keys = (set(base) | keys) & v.keys()
        else:
            for name in common_keys:
                source = tensors[name][0].view(torch.uint8)
                target = v[name].view(torch.uint8)
                target.copy_(source)
                assert torch.equal(target, source), name
        records.append(
            dict(
                rank=r,
                history=h,
                prompt=src["prompt"],
                embedding_match=True,
                per_layer=sorted(keys),
                other=sorted(base.keys() - keys),
                layers=40,
            )
        )
        Path("aligned.json").write_text(json.dumps(records, indent=2))
        print("rank ready", r, time.monotonic() - start, flush=True)


def experts(tensors, schema):
    source = Path((root / "real-moe-dir").read_text().strip())
    sizes = json.loads((root / "real-moe-sizes.json").read_text())
    assert (root / "real-moe-ready").exists()
    shared = json.loads((root / "real-shared.json").read_text())
    shared_path = Path(shared["path"])
    packed = {}
    for key, (shape, dtype, upload_shape) in schema.items():
        if key in sizes:
            count = sizes[key] * 320
            path = source / key
        else:
            count = shared["sizes"][key]
            path = shared_path / key
        assert path.stat().st_size == count
        raw = torch.from_file(str(path), shared=True, size=count, dtype=torch.uint8).view(dtype)
        tensors[key] = raw.view(shape)
        if upload_shape is not None:
            packed[key] = raw.view(upload_shape)
    return packed


def validate_aligned(outputs, tensors, audit, sentinel):
    assert Path("initial-writes.pt").exists()
    assert len(audit) == 2, audit
    checks = []
    for r in range(8):
        checked = dict(rank=r)
        for k in ("hidden_states", "logits", "dspark_target_hidden"):
            row = outputs[k][r]
            if k == "dspark_target_hidden":
                row = row[: int(tensors["counts"][r, 1])]
            if k == "logits":
                row = row[tensors["logit_rows"][r] >= 0]
                assert len(row) == max(1, tokens // 4096)
                if tokens == 4096:
                    assert tuple(row.shape) == (1, 129280)
                    checked["greedy"] = int(row[0].float().argmax())
            checked[k] = [
                bool(torch.isfinite(row).all()),
                int(torch.count_nonzero(row)),
                float(row.abs().max()),
            ]
        checked["sampled"] = outputs["sampled_ids"][r].tolist()
        written = []
        if "draft_window_cache" in outputs:
            for l in range(3):
                slots = tensors["draft_context_slots"][r, l]
                c = outputs["draft_window_cache"][r, l].reshape(-1, 528)
                mask = torch.zeros(len(c), dtype=torch.bool)
                mask[slots[slots >= 0].long()] = True
                written.append(
                    [
                        int(mask.sum()),
                        int((c[mask] != sentinel).any(1).sum()),
                        int((c[~mask] != sentinel).any(1).sum()),
                    ]
                )
        checked["draft_rows"] = written
        checks.append(checked)
        print("output checks", checked, flush=True)
    Path("sanity.json").write_text(json.dumps(dict(audit=audit, checks=checks), indent=2))
    for a in checks:
        assert all(a[k][0] and a[k][1] > 0 for k in ("hidden_states", "logits", "dspark_target_hidden")), a
        assert all(x[0] == x[1] and x[0] > 0 and x[2] == 0 for x in a["draft_rows"]), a
    print("[FWD] Aligned output sanity checks passed.", flush=True)


def save_prefill_handoff(outputs, path=None):
    """Persist the natural Prefill cache state for a continuation Decode runner."""
    path = path or __import__("os").environ.get("PREFILL_HANDOFF", "prefill-handoff.pt")
    names = (
        "window_cache", "compressed_cache", "index_cache", "index_scales",
        "state_cache", "draft_window_cache", "position_ids",
    )
    missing = [name for name in names if name not in outputs]
    if missing:
        raise ValueError(f"Prefill output is missing Decode handoff tensors: {missing}")
    torch.save({name: outputs[name].detach().cpu().contiguous() for name in names}, path)
    print(f"[HANDOFF] wrote {path} with {len(names)} tensors", flush=True)


def protect_history(tensors, *, diagnostic):
    """Restore the captured KV before each timed call or diagnostic pass."""
    updates = []
    for r in range(8):
        v = {k: t[r] for k, t in tensors.items()}

        def watch(key, ids):
            x = v[key]
            y = x.view(torch.uint8).reshape(len(x), -1, x.shape[-1])
            rows = ids.long().flatten()
            rows = rows[rows >= 0].unique()
            updates.append((y, rows))

        watch("window_cache", torch.cat([v["window_slots"].flatten(), v["history_slots"].flatten()]))
        if "draft_window_cache" in v:
            watch("draft_window_cache", v["draft_context_slots"])
        for key in ["compressed_cache", "index_cache", "index_scales"]:
            a = v[key]
            y = a.view(torch.uint8)
            for arr, idx in [(y[:3], v["c2a_compressed_slots"]), (y[3:], v["c1a_compressed_slots"])]:
                rows = idx.long().flatten()
                updates.append(
                    (arr.view(1 if arr.shape[0] == 2 else 3, -1, a.shape[-1]), rows[rows >= 0].unique())
                )
        y = v["state_cache"].view(torch.uint8).reshape(1, 1, -1)
        updates.append((y, torch.tensor([0])))
    back = Path("initial-writes.pt")
    if back.exists():
        saved = torch.load(back, weights_only=True, map_location="cpu", mmap=True)
    else:
        saved = [y.index_select(1, idx) for y, idx in updates]
        torch.save(saved, back)

    def restore():
        for (y, rows), original in zip(updates, saved, strict=True):
            y.index_copy_(1, rows, original)
            assert torch.equal(y.index_select(1, rows), original)
        print("[INPUT] restored all active cache slots", sum(x.nbytes for x in saved), flush=True)

    if not diagnostic:
        return restore

    from pypto.runtime import distributed_runner as dr

    wrapped = dr._run_l3_swimlane_two_pass

    def run(dc, config, dfx_base, run_pass):
        def dispatch(*args, **kwargs):
            restore()
            return run_pass(*args, **kwargs)

        return wrapped(dc, config, dfx_base, dispatch)

    dr._run_l3_swimlane_two_pass = run
    return None


def sampling(tensors):
    for rank in range(8):
        src = torch.load(directory / f"sampler-{rank}.pt", map_location="cpu", weights_only=True)
        for name, val in src.items():
            dest = tensors["sampling_" + name][rank]
            assert dest.numel() == val.numel(), (rank, name, dest.shape, val.shape)
            dest.copy_(val.contiguous().view(dest.dtype).reshape(dest.shape))
            assert torch.equal(dest.contiguous().view(torch.uint8), val.reshape(dest.shape).view(torch.uint8))
    print("[INPUT] Exact replay sampling controls loaded", flush=True)


def rolling_layout(requests):
    if tokens == 4096:
        return torch.arange(4, dtype=torch.int32).reshape(1, 4)
    layer = torch.load(directory / "kv0.pt", map_location="cpu", mmap=True, weights_only=True)["layers"][0]
    ring = layer["swa_ring_rows"]
    pages_per_request = (ring + 127) // 128
    return torch.arange(requests * pages_per_request, dtype=torch.int32).reshape(requests, pages_per_request)
