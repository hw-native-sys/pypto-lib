# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""DeepSeek-V4 Indexer KV Compressor (decode incremental, ratio=4 overlap)."""

from functools import partial

if __name__ == "__main__":
    import sys

    default_capacity = 16384
    has_max_seq_len = any(
        arg == "--max-seq-len" or arg.startswith("--max-seq-len=") for arg in sys.argv[1:]
    )
    is_replay = any(
        arg in ("--golden-data", "--runtime-dir")
        or arg.startswith("--golden-data=")
        or arg.startswith("--runtime-dir=")
        for arg in sys.argv[1:]
    )
    if not has_max_seq_len and not is_replay:
        sys.argv.extend(("--max-seq-len", str(default_capacity)))

if __package__:
    from .config import FLASH as M, FP32_NEG_INF, INT8_SCALE_MAX, INT8_AMAX_EPS
else:
    from config import FLASH as M, FP32_NEG_INF, INT8_SCALE_MAX, INT8_AMAX_EPS
if __package__:
    from .decode_shapes import (
        DECODE_BATCH,
        DECODE_SEQ,
        BLOCK_SIZE,
        C4A_COMPRESSOR_BLOCK_SIZE,
        DECODE_IDX_BLOCK_NUM,
        IDX_CACHE_MAX_BLOCKS,
    )
else:
    from decode_shapes import DECODE_BATCH, DECODE_SEQ, BLOCK_SIZE, C4A_COMPRESSOR_BLOCK_SIZE, DECODE_IDX_BLOCK_NUM, IDX_CACHE_MAX_BLOCKS
if __package__:
    from .decode_compressors import (
        _legal_boundary_starts,
        build_tensor_specs_indexer,
        compare_compressor_kv,
        compressor_test_indexer as compressor_test,
        golden_compressor_indexer,
        indexer_cache_compare_fn as shared_indexer_cache_compare_fn,
        indexer_compressor as indexer_compressor,
    )
else:
    from decode_compressors import (
        _legal_boundary_starts,
        build_tensor_specs_indexer,
        compare_compressor_kv,
        compressor_test_indexer as compressor_test,
        golden_compressor_indexer,
        indexer_cache_compare_fn as shared_indexer_cache_compare_fn,
        indexer_compressor as indexer_compressor,
    )


# model config
B = DECODE_BATCH
S = DECODE_SEQ
EPS = M.rms_norm_eps
D = M.hidden_size
HEAD_DIM = M.index_head_dim
ROPE_HEAD_DIM = M.qk_rope_head_dim
MAX_SEQ_LEN = M.max_position_embeddings

# kernel-local (ratio-4 overlapping compressor)
COMPRESS_RATIO = 4
IDX_STORAGE_BLOCK_SIZE = BLOCK_SIZE // COMPRESS_RATIO
OVERLAP = COMPRESS_RATIO == 4
COFF = 1 + int(OVERLAP)
OUT_DIM = COFF * HEAD_DIM
COMPRESS_STATE_BLOCK_SIZE = C4A_COMPRESSOR_BLOCK_SIZE
COMPRESS_STATE_PHYSICAL_BLOCKS = 65
COMPRESS_STATE_MAX_BLOCKS = (MAX_SEQ_LEN + COMPRESS_STATE_BLOCK_SIZE - 1) // COMPRESS_STATE_BLOCK_SIZE
COMPRESS_STATE_BLOCK_NUM = COMPRESS_STATE_PHYSICAL_BLOCKS
COMPRESS_STATE_DIM = 2 * OUT_DIM
IDX_CACHE_BLOCK_NUM = DECODE_IDX_BLOCK_NUM

def golden_compressor(tensors):
    """Torch reference for Compressor.forward (decode branch, ratio=4 overlap)."""
    import torch

    if __package__:
        from .utils import bf16_matmul_fp32
    else:
        from utils import bf16_matmul_fp32

    # Unmapped boundaries and non-boundary rows are outside the output write set.
    tensors["kv"].fill_(float("nan"))

    x = tensors["x"].float()
    compress_state = tensors["compress_state"]
    compress_state_block_table = tensors["compress_state_block_table"]
    wkv = tensors["wkv"].float()
    wgate = tensors["wgate"].float()
    ape = tensors["ape"]
    norm_w = tensors["norm_w"]
    cos = tensors["cos"]
    sin = tensors["sin"]
    hadamard = tensors["hadamard"].float()
    idx_kv_cache = tensors["idx_kv_cache"]
    idx_kv_scale = tensors["idx_kv_scale"]
    position_ids = tensors["position_ids"].to(torch.int64)
    idx_slot_mapping = tensors["idx_slot_mapping"].to(torch.int64)
    inner_state_slot_mapping = tensors["inner_state_slot_mapping"].to(torch.int64)
    bsz, _, _ = x.shape
    ratio, rd = COMPRESS_RATIO, ROPE_HEAD_DIM

    kv = bf16_matmul_fp32(x, wkv.t())  # [B, S, OUT_DIM]  (wkv stored [OUT_DIM, D] for b_trans)
    score = bf16_matmul_fp32(x, wgate.t())  # [B, S, OUT_DIM]

    # Each boundary stays at its input token index, as in the device output.
    pooled = torch.zeros(bsz, S, HEAD_DIM, dtype=torch.float32, device=x.device)
    visible_boundaries = []
    score = score + ape[position_ids % ratio]

    def read_pool_row(b, abs_pos, half):
        if abs_pos < 0:
            return (
                torch.zeros(HEAD_DIM, dtype=torch.float32, device=x.device),
                torch.full((HEAD_DIM,), float("-inf"), dtype=torch.float32, device=x.device),
            )
        first_pos = int(position_ids[b, 0].item())
        channel = half * HEAD_DIM
        if abs_pos >= first_pos:
            token = abs_pos - first_pos
            return kv[b, token, channel : channel + HEAD_DIM], score[b, token, channel : channel + HEAD_DIM]
        blk_id = int(compress_state_block_table[b, abs_pos // COMPRESS_STATE_BLOCK_SIZE].item())
        if blk_id < 0:
            return (
                torch.zeros(HEAD_DIM, dtype=torch.float32, device=x.device),
                torch.full((HEAD_DIM,), float("-inf"), dtype=torch.float32, device=x.device),
            )
        intra = abs_pos % COMPRESS_STATE_BLOCK_SIZE
        return (
            compress_state[blk_id, intra, channel : channel + HEAD_DIM],
            compress_state[blk_id, intra, OUT_DIM + channel : OUT_DIM + channel + HEAD_DIM],
        )

    # Read every prefix window before a commit can overwrite rolling physical state.
    for b in range(bsz):
        first_pos = int(position_ids[b, 0].item())
        first_boundary_s = ratio - 1 - first_pos % ratio
        for boundary_s in range(first_boundary_s, S, ratio):
            if int(idx_slot_mapping[b, boundary_s].item()) < 0:
                continue
            boundary_end = int(position_ids[b, boundary_s].item())
            current_start = boundary_end - ratio + 1
            rows = [read_pool_row(b, pos, 0) for pos in range(current_start - ratio, current_start)]
            rows += [read_pool_row(b, pos, 1) for pos in range(current_start, boundary_end + 1)]
            kvs = torch.stack([row[0] for row in rows])
            scs = torch.stack([row[1] for row in rows])
            pooled[b, boundary_s] = (kvs * scs.softmax(dim=0)).sum(dim=0)
            visible_boundaries.append((b, boundary_s))

    for b in range(bsz):
        for token in range(S):
            state_row = int(inner_state_slot_mapping[b, token].item())
            if state_row >= 0:
                blk_id = state_row // COMPRESS_STATE_BLOCK_SIZE
                intra = state_row % COMPRESS_STATE_BLOCK_SIZE
                compress_state[blk_id, intra, :OUT_DIM] = kv[b, token]
                compress_state[blk_id, intra, OUT_DIM:] = score[b, token]

    tensors["compress_state"][:] = compress_state

    def rmsnorm(x, w):
        x = x.float()
        var = x.square().mean(-1, keepdim=True)
        x = x * torch.rsqrt(var + EPS)
        return w * x

    for b, boundary_s in visible_boundaries:
        kv_b = rmsnorm(pooled[b : b + 1, boundary_s : boundary_s + 1], norm_w)

        x_pair = kv_b[..., -rd:].unflatten(-1, (-1, 2))
        x0, x1 = x_pair[..., 0], x_pair[..., 1]
        cos_v, sin_v = cos[b * S + boundary_s].view(-1), sin[b * S + boundary_s].view(-1)
        y0 = x0 * cos_v - x1 * sin_v
        y1 = x0 * sin_v + x1 * cos_v

        kv_b = torch.cat([kv_b[..., :-rd], torch.stack([y0, y1], dim=-1).flatten(-2)], dim=-1)

        kv_b = bf16_matmul_fp32(kv_b.to(torch.bfloat16).float(), hadamard)

        cache_row = int(idx_slot_mapping[b, boundary_s].item())
        if cache_row >= 0:
            tensors["kv"][b : b + 1, boundary_s : boundary_s + 1, :] = kv_b
            blk_id = cache_row // IDX_STORAGE_BLOCK_SIZE
            intra = cache_row % IDX_STORAGE_BLOCK_SIZE
            # C8 quant-on-write: quantize the bf16-rounded compressed row to int8 + per-position scale
            row_bf16 = kv_b[0, 0].to(torch.bfloat16).float()
            amax = row_bf16.abs().amax().clamp_min(INT8_AMAX_EPS)
            scale_q = torch.div(torch.full_like(amax, INT8_SCALE_MAX), amax)
            idx_kv_cache[blk_id, intra, 0] = (
                torch.round(row_bf16 * scale_q).to(torch.int32).to(torch.float16).to(torch.int8)
            )
            idx_kv_scale[blk_id, intra, 0, 0] = 1.0 / scale_q

    tensors["idx_kv_cache"][:] = idx_kv_cache
    tensors["idx_kv_scale"][:] = idx_kv_scale


def build_tensor_specs(start_pos=None):
    import torch  # type: ignore[import]

    if __package__:
        from .utils import (
            block_table,
            compressed_slot_mapping,
            csa_decode_start_set,
            position_ids_from_starts,
            resolve_start_positions,
            state_slot_mapping,
        )
    else:
        from utils import (
            block_table,
            compressed_slot_mapping,
            csa_decode_start_set,
            position_ids_from_starts,
            resolve_start_positions,
            state_slot_mapping,
        )
    from golden import TensorSpec

    if __package__:
        from .utils import build_rope_tables, materialize_half_rope_tables
    else:
        from utils import build_rope_tables, materialize_half_rope_tables

    shared_freqs_cos, shared_freqs_sin = build_rope_tables(M, COMPRESS_RATIO, dtype=torch.bfloat16)

    def init_x():
        return torch.rand(B, S, D)

    def init_compress_state():
        state = torch.zeros(COMPRESS_STATE_BLOCK_NUM, COMPRESS_STATE_BLOCK_SIZE, COMPRESS_STATE_DIM)
        state[:, :, OUT_DIM:] = FP32_NEG_INF
        return state

    def init_compress_state_block_table():
        return block_table(
            batch=B,
            table_blocks=COMPRESS_STATE_MAX_BLOCKS,
            physical_blocks=COMPRESS_STATE_PHYSICAL_BLOCKS,
        )

    # Calibrated to the real DeepSeek-V4-Flash CSA inner (indexer) compressor (mean l8/l32 of
    # extract_weights_flash): zero-mean Gaussian BF16 weights at the measured std; the RMSNorm
    # gamma centers near the measured mean (not ones / not uniform).
    def init_wkv():
        return torch.randn(OUT_DIM, D) * 0.0293

    def init_wgate():
        return torch.randn(OUT_DIM, D) * 0.0512

    def init_ape():
        return torch.randn(COMPRESS_RATIO, OUT_DIM) * 0.1528

    def init_norm_w():
        return 0.6850 + 0.2610 * torch.randn(HEAD_DIM)

    def init_rope_positions():
        positions = init_position_ids().to(torch.int64)
        boundaries = (positions + 1) % COMPRESS_RATIO == 0
        return torch.where(boundaries, positions - COMPRESS_RATIO + 1, 0).reshape(-1)

    def init_cos():
        return materialize_half_rope_tables(shared_freqs_cos, shared_freqs_sin, init_rope_positions())[0]

    def init_sin():
        return materialize_half_rope_tables(shared_freqs_cos, shared_freqs_sin, init_rope_positions())[1]

    def init_hadamard():
        return torch.rand(HEAD_DIM, HEAD_DIM) * (HEAD_DIM**-0.5)

    def init_idx_kv_cache():
        return torch.zeros(IDX_CACHE_BLOCK_NUM, IDX_STORAGE_BLOCK_SIZE, 1, HEAD_DIM, dtype=torch.int8)

    def init_idx_kv_scale():
        return torch.zeros(IDX_CACHE_BLOCK_NUM, IDX_STORAGE_BLOCK_SIZE, 1, 1)

    def init_idx_block_table():
        return block_table(
            batch=B,
            table_blocks=IDX_CACHE_MAX_BLOCKS,
            physical_blocks=IDX_CACHE_BLOCK_NUM,
        )

    def init_default_start_pos():
        # Canonical CSA start-position set (ratio-4 compressor + indexer + sliding-window + 8k),
        # legalized for reduced-capacity replay when MAX_SEQ_LEN < 8192 + S.
        starts = csa_decode_start_set(
            batch=B, seq=S, compress_ratio=COMPRESS_RATIO, state_block_size=COMPRESS_STATE_BLOCK_SIZE
        )
        return _legal_boundary_starts(
            starts,
            COMPRESS_RATIO,
            max_seq_len=MAX_SEQ_LEN,
            seq=S,
        )

    def init_start_pos():
        return resolve_start_positions(
            start_pos,
            batch=B,
            seq=S,
            max_seq_len=MAX_SEQ_LEN,
            default_fn=init_default_start_pos,
        )

    def init_position_ids():
        return position_ids_from_starts(init_start_pos(), seq=S)

    def init_inner_state_slot_mapping():
        return state_slot_mapping(
            init_position_ids(),
            init_compress_state_block_table(),
            state_block_size=COMPRESS_STATE_BLOCK_SIZE,
        )

    def init_idx_slot_mapping():
        positions = init_position_ids()
        return compressed_slot_mapping(
            positions,
            init_idx_block_table(),
            compress_ratio=COMPRESS_RATIO,
            block_size=IDX_STORAGE_BLOCK_SIZE,
        )

    return [
        TensorSpec("x", [B, S, D], torch.bfloat16, init_value=init_x),
        TensorSpec("kv", [B, S, HEAD_DIM], torch.float32),
        TensorSpec(
            "compress_state",
            [COMPRESS_STATE_BLOCK_NUM, COMPRESS_STATE_BLOCK_SIZE, COMPRESS_STATE_DIM],
            torch.float32,
            init_value=init_compress_state,
        ),
        TensorSpec(
            "compress_state_block_table",
            [B, COMPRESS_STATE_MAX_BLOCKS],
            torch.int32,
            init_value=init_compress_state_block_table,
        ),
        TensorSpec("wkv", [OUT_DIM, D], torch.bfloat16, init_value=init_wkv),
        TensorSpec("wgate", [OUT_DIM, D], torch.bfloat16, init_value=init_wgate),
        TensorSpec("ape", [COMPRESS_RATIO, OUT_DIM], torch.float32, init_value=init_ape),
        TensorSpec("norm_w", [HEAD_DIM], torch.bfloat16, init_value=init_norm_w),
        TensorSpec("cos", [B * S, ROPE_HEAD_DIM // 2], torch.float32, init_value=init_cos),
        TensorSpec("sin", [B * S, ROPE_HEAD_DIM // 2], torch.float32, init_value=init_sin),
        TensorSpec("hadamard", [HEAD_DIM, HEAD_DIM], torch.bfloat16, init_value=init_hadamard),
        TensorSpec(
            "idx_kv_cache",
            [IDX_CACHE_BLOCK_NUM, IDX_STORAGE_BLOCK_SIZE, 1, HEAD_DIM],
            torch.int8,
            init_value=init_idx_kv_cache,
        ),
        TensorSpec(
            "idx_kv_scale",
            [IDX_CACHE_BLOCK_NUM, IDX_STORAGE_BLOCK_SIZE, 1, 1],
            torch.float32,
            init_value=init_idx_kv_scale,
        ),
        TensorSpec("position_ids", [B, S], torch.int32, init_value=init_position_ids),
        TensorSpec("idx_slot_mapping", [B, S], torch.int64, init_value=init_idx_slot_mapping),
        TensorSpec("inner_state_slot_mapping", [B, S], torch.int64, init_value=init_inner_state_slot_mapping),
    ]


def indexer_cache_compare_fn():
    """Apply numerical tolerances only to allocator-mapped cache rows."""
    from golden import mapped_pool_ratio_allclose

    return {
        "idx_kv_cache": mapped_pool_ratio_allclose(
            "idx_slot_mapping", mapping_shape=(B, S), block_size=IDX_STORAGE_BLOCK_SIZE,
            pool_name="idx_kv_cache", atol=1, rtol=0, max_error_ratio=0.01,
        ),
        "idx_kv_scale": mapped_pool_ratio_allclose(
            "idx_slot_mapping", mapping_shape=(B, S), block_size=IDX_STORAGE_BLOCK_SIZE,
            pool_name="idx_kv_scale", atol=1e-4, rtol=1.0 / 128, max_error_ratio=0.01,
        ),
    }


if __name__ == "__main__":
    import argparse
    from golden import ratio_allclose, run

    parser = argparse.ArgumentParser()
    parser.add_argument("-p", "--platform", type=str, default="a2a3",
                        choices=["a2a3", "a2a3sim", "a5", "a5sim"])
    parser.add_argument("--sim", action="store_true")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--start-pos", type=int, default=None,
                        help="Uniform fixture-only start_pos override for all batches; "
                             "default (unset) uses the canonical per-batch CSA set that includes the 8k point.")
    parser.add_argument("--enable-chip-swimlane", action="store_true", default=False)
    parser.add_argument("--runtime-dir", type=str, default=None)
    parser.add_argument("--golden-data", type=str, default=None)
    parser.add_argument("--dump-passes", action="store_true", default=False)
    parser.add_argument("--compile-only", action="store_true", default=False)
    if __package__:
        from .decode_shapes import CONTEXT_CAPACITY
    else:
        from decode_shapes import CONTEXT_CAPACITY

    parser.add_argument(
        "--max-seq-len",
        type=int,
        default=CONTEXT_CAPACITY,
        help="import-time context capacity (standalone default 16384; serving/replay default 1048576)",
    )
    args = parser.parse_args()

    is_replay = args.runtime_dir is not None or args.golden_data is not None
    specs = build_tensor_specs(args.start_pos) if is_replay else build_tensor_specs_indexer(args.start_pos)
    golden_fn = golden_compressor if is_replay else golden_compressor_indexer
    cache_compare = indexer_cache_compare_fn() if is_replay else shared_indexer_cache_compare_fn()

    result = run(
        compile_only=args.compile_only,
        fn=compressor_test,
        specs=specs,
        golden_fn=golden_fn,
        golden_data=args.golden_data,
        runtime_dir=args.runtime_dir,
        config=dict(
            dump_passes=args.dump_passes,
            backend_type=args.platform.removesuffix("sim"),
            execution_mode=args.sim or args.platform.endswith("sim"),
            device_id=args.device,
            enable_chip_swimlane=args.enable_chip_swimlane,
        ),
        rtol=1e-3,
        atol=1e-3,
        compare_fn={
            "kv": partial(compare_compressor_kv, ratio=COMPRESS_RATIO, mapping_name="idx_slot_mapping"),
            "compress_state": ratio_allclose(atol=1e-3, rtol=1e-3, max_error_ratio=0.0),
            **cache_compare,
        },
    )
    if not result.passed:
        if result.error:
            print(result.error)
        raise SystemExit(1)
