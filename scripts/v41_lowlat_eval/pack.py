# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Export or spot-check a native or NZ lowlat TP8 v1 pack directly from a V4.1 checkpoint."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from functools import cache
import math
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import torch
from torch.nn.functional import pad

from scripts.v41_dspark_eval import data_io
from scripts.v41_lowlat_eval import program
from scripts.v41_lowlat_eval.weights import WeightPack, _HEADER, _REQUIRED, _SHARED, _TP


def _reader(checkpoint):
    index = data_io.load_json(checkpoint / "model.safetensors.index.json")["weight_map"]
    mapped = cache(data_io.MappedSafetensorsFile)
    dtypes = {"I8": torch.uint8, "F8_E4M3": torch.uint8, "F8_E8M0": torch.uint8,
              "BF16": torch.bfloat16, "F32": torch.float32}

    def read(name):
        source = mapped(checkpoint / index[name])
        entry = source.header[name]
        start, end = entry["data_offsets"]
        if not 0 <= start < end <= source.tensor.nbytes - source.data_base:
            raise ValueError(f"Invalid checkpoint span for {name}")
        raw = source.tensor.narrow(0, source.data_base + start, end - start)
        return raw.view(dtypes[entry["dtype"]]).reshape(entry["shape"])

    return read


def _replicate(value):
    return value.unsqueeze(0).expand(_TP, *value.shape)


def _split(value, axis):
    return value.unflatten(axis, (_TP, -1)).movedim(axis, 0)


def _projection(read, quant, source, name, axis, slot):
    """Split checkpoint [N, K] matrices on N or K before packing the local [K, N] tiles."""
    weight, scale = read(source + ".weight"), read(source + ".scale")
    if tuple(scale.shape) != tuple(d // 32 for d in weight.shape):
        raise ValueError(f"Invalid FP8 scales for {source}")
    if axis is not None:
        weight, scale = _split(weight, axis), _split(scale, axis)
    weight = weight.transpose(-1, -2)
    scale = scale.transpose(-1, -2).repeat_interleave(32, dim=-1)
    if name.endswith("shared_w2"):
        weight = pad(weight, (0, 0, 0, 32))
        scale = pad(scale, (0, 0, 0, 1))
    if name != "engram_wkv":
        weight = quant.pack_fp8_nz(weight)
    scale = quant.pack_mx_b_scale(scale)
    if axis is None:
        weight, scale = _replicate(weight), _replicate(scale)
    yield name, slot, weight.view(torch.float8_e4m3fn)
    yield name.removesuffix("_weight") + "_scale", slot, scale.view(torch.float8_e8m0fnu)


def _routed(read, quant, source, prefix, slot, *, layout="native"):
    """Unpack one expert's input-axis FP4 pairs and align each TP8 shard to 320 channels."""
    w, s = {}, {}
    for projection in (1, 2, 3):
        key = f"{source}.w{projection}"
        payload, scale = read(key + ".weight"), read(key + ".scale")
        if scale.shape != (payload.shape[0], payload.shape[1] // 16):
            raise ValueError(f"Invalid routed scales for {key}")
        logical = torch.stack((payload & 15, payload >> 4), dim=-1).flatten(1).T
        axis = 0 if projection == 2 else 1
        w[projection] = pad(_split(logical, axis), (0, 0, 0, 32) if axis == 0 else (0, 32))
        s[projection] = pad(_split(scale.T, axis), (0, 0, 0, 1) if axis == 0 else (0, 32), value=127)
    w13 = quant.pack_fp4_w13_lanes(w[1], w[3])
    down = quant.pack_fp4_panels(w[2], 256)
    if layout == "nz":
        # The model repacks both matrices together, including W2's 256 -> 160 panel change.
        w13, down = quant.pack_routed_nz(w13, down)
    yield prefix + "routed_w13", slot, w13
    yield prefix + "routed_w2", slot, down
    for name, codes in (("w13", quant.interleave_w13(s[1], s[3])), ("w2", s[2])):
        packed = quant.pack_mx_b_scale_banks(codes).view(torch.float8_e8m0fnu)
        yield prefix + "routed_" + name + "_scale", slot, packed


def _pieces(read, quant, sample, *, layout="native"):
    """Yield rank-major slices indexed by layer or by flattened layer and expert."""
    yield "target_embedding_weight", 0, _split(read("embed.weight"), 0)
    yield "lm_head_weight", 0, quant.pack_bf16_nz(_split(read("head.weight"), 0).transpose(1, 2))
    for key, field in (
        ("norm.weight", "final_norm_weight"), ("mtp.0.main_norm.weight", "draft_main_norm_weight"),
        ("mtp.2.norm.weight", "markov_final_norm_weight"),
        ("mtp.2.markov_head.embed.weight", "markov_markov_w1"),
        ("mtp.2.markov_head.head.weight", "markov_markov_w2"),
    ):
        yield field, 0, _replicate(read(key))
    yield "markov_confidence_weight", 0, _replicate(read("mtp.2.confidence_head.proj.weight").float())
    yield from _projection(read, quant, "mtp.0.main_proj", "draft_main_proj_weight", None, 0)
    for slot, layer in enumerate((1, 14)):
        src = f"layers.{layer}.engram."
        gain = read(src + "q_weight").float() * read(src + "k_weight").float()
        yield "engram_weight", slot, _replicate(gain)
        yield from _projection(read, quant, src + "wkv", "engram_wkv", 0, slot)
    for slot, layer in enumerate((2, 8, 14, 20, 24, 28, 32, 36)):
        src = f"layers.{layer}.attn."
        if slot < 4:
            yield "compressor_norm_weight", slot, _replicate(read(src + "compressor.norm.weight"))
            for key in (("wkv", "wgate") if slot < 3 else ("wkv",)):
                name = ("c2a_" if slot < 3 else "c1a_") + "compressor_" + key
                value = quant.pack_bf16_nz(read(src + "compressor." + key + ".weight").T)
                yield name, slot if slot < 3 else 0, _replicate(value)
            wk = quant.pack_bf16_nz(read(src + "indexer.wk.weight").T)
            norm = read(src + "indexer.k_norm.weight")
        else:
            wk = torch.zeros((512, 128), dtype=torch.bfloat16)
            norm = torch.zeros(128, dtype=torch.bfloat16)
        yield "index_wk", slot, _replicate(wk)
        yield "index_norm_weight", slot, _replicate(norm)
        projection = quant.pack_bf16_nz(read(src + "indexer.weights_proj.weight").T)
        yield "index_weights_proj", slot, _replicate(projection)
        yield from _projection(read, quant, src + "indexer.wq_b", "index_wq_b", None, slot)

    for stack, prefix, layers, experts in (("layers", "", 40, 384), ("mtp", "draft_", 3, 128)):
        for layer in ((0, layers - 1) if sample else range(layers)):
            print(f"Packing {stack}.{layer}", flush=True)
            src = f"{stack}.{layer}."
            hc = ("hc_attn_fn", "hc_attn_scale", "hc_attn_base", "hc_ffn_fn", "hc_ffn_scale", "hc_ffn_base")
            for key in hc:
                yield prefix + key, layer, _replicate(read(src + key))
            for key, name in (
                ("attn_norm.weight", "attn_norm_weight"), ("ffn_norm.weight", "ffn_norm_weight"),
                ("attn.kv_norm.weight", "kv_norm_weight"), ("attn.q_norm.weight", "q_norm_weight"),
                ("ffn.gate.weight", "gate_weight"), ("ffn.gate.bias", "correction_bias"),
            ):
                yield prefix + name, layer, _replicate(read(src + key))
            yield prefix + "attn_sink", layer, _split(read(src + "attn.attn_sink"), 0)
            for key, axis in (("wq_a", None), ("wq_b", 0), ("wkv", None), ("wo_a", 0), ("wo_b", 1)):
                yield from _projection(read, quant, src + "attn." + key, prefix + key, axis, layer)
            for key, axis in (("w1", 0), ("w2", 1), ("w3", 0)):
                shared = src + "ffn.shared_experts." + key
                yield from _projection(read, quant, shared, prefix + "shared_" + key, axis, layer)
            for expert in ((0, experts - 1) if sample else range(experts)):
                slot = layer * experts + expert
                yield from _routed(read, quant, src + f"ffn.experts.{expert}", prefix, slot, layout=layout)


def _records(specs):
    records = {}
    for spec in specs:
        if spec.name in _REQUIRED:
            records[spec.name] = dict(
                file=_SHARED.get(spec.name, spec.name) + ".bin",
                shape=list(spec.shape), dtype=str(spec.dtype).removeprefix("torch."),
                nbytes=math.prod(spec.shape) * spec.dtype.itemsize,
            )
    if records.keys() != _REQUIRED:
        raise ValueError("Lowlat model is missing expected weight inputs")
    return records


def _transfer(pieces, records, directory, reference=None):
    """Check byte offsets per rank. Export every slot or compare boundary ranks of selected slots."""
    with ExitStack() as stack:
        cursors = {}
        streams = {}
        for name, slot, value in pieces:
            entry = records[name]
            shard_size = entry["nbytes"] // _TP
            length = value.nbytes // _TP
            start = slot * length
            if (value.shape[0] != _TP or entry["dtype"] != str(value.dtype).removeprefix("torch.")
                    or start + length > shard_size or slot < 0):
                raise ValueError(f"Invalid {name} slot {slot}")
            if reference is None:
                if start != cursors.get(name, 0):
                    raise ValueError(f"Out-of-order {name} slot {slot}")
                if name not in streams:
                    streams[name] = stack.enter_context((directory / entry["file"]).open("xb"))
                for rank in range(_TP):
                    stream = streams[name]
                    stream.seek(rank * shard_size + start)
                    if stream.write(value[rank].contiguous().view(torch.uint8).numpy()) != length:
                        raise OSError(f"Incomplete write of {name}")
            else:
                for rank in (0, _TP - 1):
                    expected = value[rank].contiguous().view(torch.uint8).reshape(-1)
                    paths = [name] + [alias for alias, key in _SHARED.items() if name == key]
                    for key in paths:
                        packed = reference.tensor(key)[rank].view(torch.uint8).reshape(-1)
                        if not torch.equal(packed[start:start + length], expected):
                            raise ValueError(f"Weight mismatch in {key} rank {rank} slot {slot}")
            cursors[name] = start + length
        for name in records.keys() - _SHARED.keys():
            if name not in cursors or (reference is None and cursors[name] != records[name]["nbytes"] // _TP):
                raise ValueError(f"Incomplete coverage for {name}")


def main():
    from scripts.v41_dspark_eval import versions
    from scripts.v41_lowlat_eval.eval import _configure

    parser = argparse.ArgumentParser(description=__doc__)
    parser.set_defaults(command="prepare", lowlat=True)
    versions.add_mode_arg(parser)
    parser.add_argument("--workdir", type=Path, default=Path("build_output/v41_lowlat_eval"))
    parser.add_argument("--routed-layout", choices=("nz", "native"), help="Routed weight pack, default nz in latest and native in fixed")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights-dir", type=Path, required=True)
    parser.add_argument("--verify-only", action="store_true",
                        help="compare samples on ranks 0/7 for all names, first/last layers and experts")
    args = parser.parse_args()
    checkpoint, output = args.checkpoint.resolve(), args.weights_dir.resolve()
    if not args.verify_only and output.exists():
        parser.error("Select a new output directory or use --verify-only")
    torch.set_num_threads(min(torch.get_num_threads(), 8))
    selection = _configure(args)
    layout = program.routed_layout(selection["version_mode"], args.routed_layout)
    model = program.load_entry(_TP, "real", layout=layout)
    from models.deepseek_v4_1_flash_lowlat import quant

    specs = model.build_tensor_specs()
    records = _records(specs)
    pieces = _pieces(_reader(checkpoint), quant, args.verify_only, layout=layout)
    if args.verify_only:
        _transfer(pieces, records, output, WeightPack(output, checkpoint, specs, layout=layout))
        print(f"Verified TP8 {layout} samples for {len(records)} weight names", flush=True)
        return
    data_io._engram_checkpoint_spans(checkpoint)
    output.parent.mkdir(parents=True, exist_ok=True)
    need = sum(records[name]["nbytes"] for name in records.keys() - _SHARED.keys())
    if shutil.disk_usage(output.parent).free < need:
        raise OSError(f"TP8 weights require at least {need} free bytes")
    with TemporaryDirectory(dir=output.parent) as staging:
        directory = Path(staging)
        _transfer(pieces, records, directory)
        manifest = dict(_HEADER, source_checkpoint=str(checkpoint), routed_layout=layout, tensors=records,
                        checkpoint_identity=data_io.checkpoint_identity(checkpoint))
        data_io.save_json(directory / "manifest.json", manifest)
        WeightPack(directory, checkpoint, specs, layout=layout)
        directory.rename(output)
    print(f"Wrote {len(records)} {layout} weight names to {output}", flush=True)


if __name__ == "__main__":
    main()
