# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Pure-TP prefill projections, HC, attention, cache publication and decode handoff."""

from __future__ import annotations

import pypto.language as pl
import pypto.language.distributed as pld
import torch

from .compressor import (
    _c1a_publish_normalize,
    _c1a_publish_quantize,
    _c1a_publish_rotate,
    _pool_normalize,
    _rotate_quantize,
    c1a_compressor_project,
)
from .config import (
    BLOCK_SIZE,
    COMPRESSED_CACHE_BYTES,
    DECODE_SEQ,
    DSPARK_DRAFT_LAYERS,
    DSPARK_QUERY_WIDTH,
    FLASH as M,
    LOCAL_O_WIDTH,
    MIN_WINDOW_TABLE_PAGES,
    STATE_CAPACITY,
    TP_SIZE,
    T_DYN,
    WINDOW_CACHE_BYTES,
)
from .gemm import golden_mxfp8_linear_grouped_sum
from .prefill_cp_allgather import _gather_rows_after
from .prefill_indexer import (
    FLASH_KERNELS_DIR,
    LI_INCLUDES,
    index_projection,
    materialize_kernel_source,
    pack_fp4_cache,
    projection_source,
    publish_index_rows,
)
from .qkv_proj_rope import _window_postprocess
from .quant import (
    decode_e8m0,
    quantize_mxfp8_upward_e8m0,
    unpack_fp4_e2m1,
    unpack_fp8_nz,
    unpack_mx_b_scale,
    unpack_quantized_cache,
)
from .rmsnorm import _rms_norm_rows, rms_norm

# Dynamic shape variables.
HIST_DYN = pl.dynamic("prefill_history_capacity")
MAIN_DYN = pl.dynamic("prefill_main_capacity")
MAP_DYN = pl.dynamic("prefill_physical_row_capacity")
LOCAL_T_DYN = pl.dynamic("LOCAL_T_DYN")
RANKS_DYN = pl.dynamic("RANKS_DYN")
lane_rows = pl.dynamic("lane_rows")

# Model config.
PREFILL_MAX_TOKENS = 32768
D = M.hidden_size
HEAD_DIM = M.head_dim
Q_LORA = M.q_lora_rank
QKV_WIDTH = Q_LORA + HEAD_DIM
WIDTH = M.num_attention_heads * HEAD_DIM
MX_GROUP = M.weight_block_size[0]
HC_MULT = M.hc_mult
HC_DIM = M.hc_dim
MIX_HC = M.mix_hc
HC_DIM_INV = 1.0 / HC_DIM
HC_SINKHORN_ITER = M.hc_sinkhorn_iters
HC_EPS = M.hc_eps
NORM_EPS = M.rms_norm_eps
GIB = 1 << 30

# Serialized recurrent state. Dense proposal probabilities follow the 16-word header.
STATE_ENGRAM_HISTORY_START = 7
STATE_ENGRAM_HISTORY_WIDTH = M.engram_max_ngram_size - 1
REJECTION_STATE_META_WIDTH = 16 + DSPARK_QUERY_WIDTH * M.vocab_size

# Tiling.
MERGE_ROWS = 16
PREFILL_QKV_M_TILE = 256
QUANT_TILE = 256
COMPRESSED_RECORD_BYTES = 416  # 320 + 64 + 4 rounded to one more 32-byte DMA block.
PADDING_ROW_TILE = 8
LANES = 64
MIX_PAD = 32
PRE_NORM_T_TILE = 4
PROJECTION_SPLITS = 16
PROJECTION_K_TILE = 256
PROJECTION_L0_K_TILE = 64
INCLUDES = LI_INCLUDES
PREFILL_SOURCE = materialize_kernel_source(
    '#define MLA_PREFILL\n#define LOWLAT_MLA_OCP\n#include "sparse_attention.cpp"\n',
    FLASH_KERNELS_DIR / "sparse_attention.cpp",
)
QA_SOURCE = materialize_kernel_source(
    '#include "prefill_qa_kv_proj.cpp"\n',
    FLASH_KERNELS_DIR / "prefill_qa_kv_proj.cpp",
    FLASH_KERNELS_DIR / "prefill_qb.hpp",
)


@pl.jit.extern(core_type="aic", source=QA_SOURCE, include_dirs=INCLUDES)
def _qa_kv_proj(
    payload: pl.Tensor,
    scales: pl.Tensor,
    qa: pl.Tensor,
    qa_scale: pl.Tensor,
    kv: pl.Tensor,
    kv_scale: pl.Tensor,
    projected: pl.Out[pl.Tensor],
    active: pl.Scalar[pl.INT32],
    scale_pitch: pl.Scalar[pl.INT32],
) -> None: ...


@pl.jit.inline(auto_scope=False)
def prefill_qa_kv_proj(
    payload: pl.Tensor,
    scales: pl.Tensor,
    qa: pl.Tensor,
    qa_scale: pl.Tensor,
    kv: pl.Tensor,
    kv_scale: pl.Tensor,
    projected: pl.Tensor,
    active: pl.Scalar[pl.INT32],
    worker_limit: pl.Scalar[pl.INDEX] = 32,
):
    """Project M256-padded MegaMHC rows into a shared BF16 Q-A and KV workspace."""
    workers = pl.min(worker_limit, pl.system.available_cluster_count())
    pitch = pl.cast(pl.tensor.dim(scales, 1), pl.INT32)
    with pl.spmd(workers, name_hint="qa_kv_proj"):
        _qa_kv_proj(payload, scales, qa, qa_scale, kv, kv_scale, projected, active, pitch)
    return projected


@pl.jit.inline(auto_scope=False)
def _quantize_latent(values: pl.Tensor, active: pl.Scalar[pl.INDEX], width: pl.constexpr):
    """Round a BF16 latent to OCP MXFP8 and write M16 scale boxes in MX_A_ZZ order."""
    rows = (pl.tensor.dim(values, 0) + 15) // 16 * 16
    payload = pl.create_tensor([rows, width], dtype=pl.FP8E4M3FN)
    scales = pl.create_tensor([1, rows * (width // MX_GROUP)], dtype=pl.FP8E8M0)
    tasks = rows // 16 * (width // QUANT_TILE)
    workers = pl.max(1, pl.min(tasks, pl.system.available_aiv_count()))
    with pl.spmd(workers, name_hint="prefill_quantize_latent"):
        for task in pl.range(pl.tile.get_block_idx(), tasks, workers):
            row = task // (width // QUANT_TILE) * 16
            col = task % (width // QUANT_TILE) * QUANT_TILE
            count = pl.max(0, pl.min(active - row, 16))
            tile = pl.load(values, [row, col], [16, QUANT_TILE], valid_shape=[count, QUANT_TILE])
            padded = pl.set_validshape(pl.fillpad(tile, pad_value=pl.PadValue.zero), 16, QUANT_TILE)
            data, codes = pl.quant_mx(padded, group_axis=1, quant_scale_alg="ocp")
            pl.store(data, [row, col], payload)
            pl.store(pl.reshape(codes, [1, QUANT_TILE // 2]), [0, task * (QUANT_TILE // 2)], scales)
    return payload, scales


@pl.jit.inline(auto_scope=False)
def prefill_q_norm(
    projected: pl.Tensor,
    weight: pl.Tensor,
    start: pl.Scalar[pl.INDEX],
    active: pl.Scalar[pl.INT32],
    write_latent: pl.constexpr,
):
    """Normalize Q-A and pad both MXFP8 planes to the dense indexer tile boundary."""
    rows = pl.cast(active, pl.INDEX)
    padded = pl.max(1, (rows + PREFILL_QKV_M_TILE - 1) // PREFILL_QKV_M_TILE) * PREFILL_QKV_M_TILE
    latent = pl.create_tensor([padded, Q_LORA], dtype=pl.BF16)
    rms_norm(projected[start : start + rows, :Q_LORA], weight, latent, active, Q_LORA, write_latent)
    payload, scales = _quantize_latent(latent, rows, Q_LORA)
    return latent, payload, scales


@pl.jit.extern(core_type="aic", source=projection_source("QB", TP_SIZE), include_dirs=INCLUDES)
def _tp_qb(
    x: pl.Tensor,
    scales: pl.Tensor,
    weight: pl.Tensor,
    weight_scale: pl.Tensor,
    out: pl.Out[pl.Tensor],
    active: pl.Scalar[pl.INT32],
) -> None: ...


@pl.jit.inline(auto_scope=False)
def prefill_tp_qb_proj(
    payload: pl.Tensor,
    scales: pl.Tensor,
    wq_b: pl.Tensor,
    wq_b_scale: pl.Tensor,
    output: pl.Tensor,
    active: pl.Scalar[pl.INT32],
):
    """Project rank-major MXFP8 rows to the local contiguous head shard."""
    with pl.spmd(pl.system.available_cluster_count(), name_hint="prefill_tp_qb"):
        _tp_qb(payload, scales, wq_b, wq_b_scale, output, active)
    return output


@pl.jit.extern(core_type="aic", source=projection_source("OA", TP_SIZE), include_dirs=INCLUDES)
def _tp_oa(
    payload: pl.Tensor,
    scales: pl.Tensor,
    weight: pl.Tensor,
    weight_scale: pl.Tensor,
    out: pl.Out[pl.Tensor],
    rows: pl.Scalar[pl.INDEX],
    pitch: pl.Scalar[pl.INDEX],
) -> None: ...


@pl.jit.extern(core_type="aic", source=projection_source("OB", TP_SIZE), include_dirs=INCLUDES)
def _tp_ob(
    payload: pl.Tensor,
    scales: pl.Tensor,
    weight: pl.Tensor,
    weight_scale: pl.Tensor,
    out: pl.Out[pl.Tensor],
    rows: pl.Scalar[pl.INDEX],
    pitch: pl.Scalar[pl.INDEX],
) -> None: ...


@pl.jit.inline(auto_scope=False)
def prefill_tp_o_proj(
    payload: pl.Tensor,
    scales: pl.Tensor,
    wo_a: pl.Tensor,
    wo_a_scale: pl.Tensor,
    wo_b: pl.Tensor,
    wo_b_scale: pl.Tensor,
    partial: pl.Tensor,
):
    """Project each 4096-column group, round and requantize, then produce one BF16 partial."""
    rows = pl.tensor.dim(payload, 0)
    pitch = pl.tensor.dim(scales, 1)
    latent = pl.create_tensor([rows, LOCAL_O_WIDTH], dtype=pl.BF16)
    with pl.spmd(pl.system.available_cluster_count(), name_hint="prefill_tp_oa"):
        _tp_oa(payload, scales, wo_a, wo_a_scale, latent, rows, pitch)
    quant, codes = _quantize_latent(latent, rows, LOCAL_O_WIDTH)
    with pl.spmd(pl.system.available_cluster_count(), name_hint="prefill_tp_ob"):
        _tp_ob(quant, codes, wo_b, wo_b_scale, partial, rows, rows)
    return partial


@pl.jit.extern(
    core_type="mixed",
    aic_source=PREFILL_SOURCE,
    aiv_source=PREFILL_SOURCE,
    include_dirs=INCLUDES,
    dual_aiv_dispatch=True,
)
def prefill_mla_kernel(
    q: pl.Tensor,
    sink: pl.Tensor,
    kv: pl.Tensor,
    indices: pl.Tensor,
    cos: pl.Tensor,
    sin: pl.Tensor,
    positions: pl.Tensor,
    payload: pl.Out[pl.Tensor],
    scales: pl.Out[pl.Tensor],
    scratch: pl.Out[pl.Tensor],
    active: pl.Scalar[pl.INT32],
) -> None: ...


@pl.jit.inline(auto_scope=False)
def prefill_mla(
    q: pl.Tensor,
    indices: pl.Tensor,
    kv: pl.Tensor,
    sink: pl.Tensor,
    cos: pl.Tensor,
    sin: pl.Tensor,
    positions: pl.Tensor,
    payload: pl.Tensor,
    scales: pl.Tensor,
    active: pl.Scalar[pl.INT32],
):
    """Read the resident RoPE tables using the absolute position of each query."""
    scratch = pl.create_tensor([pl.max(active, 1), WIDTH // MX_GROUP], dtype=pl.UINT8)
    with pl.spmd(pl.system.available_cluster_count(), sync_start=True, name_hint="flash_mla"):
        prefill_mla_kernel(q, sink, kv, indices, cos, sin, positions, payload, scales, scratch, active)
    return payload, scales


@pl.jit.inline(auto_scope=False)
def merge_prefill_indices(
    merged: pl.Tensor,
    window: pl.Tensor,
    selected: pl.Tensor,
    main_offset: pl.Scalar[pl.INDEX],
    active: pl.Scalar[pl.INT32],
):
    """Join workspace SWA indices with the selected gathered compressed positions.

    The native DeepInfer TopK already returns positions in the gathered compressed KV (``ks + idx``) with -1
    for missing entries, so the main part is ``selected + main_offset`` without any physical remap.
    """
    blocks = (active + MERGE_ROWS - 1) // MERGE_ROWS
    workers = pl.max(1, pl.min(blocks, 2 * pl.system.available_cluster_count()))
    with pl.spmd(workers, name_hint="prefill_merge_indices"):
        worker = pl.tile.get_block_idx()
        offset = pl.cast(main_offset, pl.INT32)
        for block in pl.range(worker, blocks, workers):
            row = block * MERGE_ROWS
            count = pl.min(MERGE_ROWS, active - row)
            swa = pl.load(
                window, [row, 0], [MERGE_ROWS, 128], valid_shape=[count, 128], target_memory=pl.Mem.Vec
            )
            pl.store(swa, [row, 0], merged)
            src = pl.load(
                selected, [row, 0], [MERGE_ROWS, 512], valid_shape=[count, 512], target_memory=pl.Mem.Vec
            )
            slots = pl.tile.reshape(pl.set_validshape(src, MERGE_ROWS, 512), [MERGE_ROWS * 512])
            out = pl.tile.create([MERGE_ROWS * 512], dtype=pl.INT32, target_memory=pl.Mem.Vec)
            with pl.reg_scope():
                full = pl.reg.full_mask(lanes=64)
                missing = pl.reg.broadcast(-1, lanes=64, dtype=pl.INT32)
                for step in pl.hardware_loop(count * 8):
                    slot = pl.reg.load(slots, step * 64, lanes=64)
                    live = pl.reg.compares(slot, 0, full, predicate="ge")
                    absolute = pl.reg.adds(slot, offset, full)
                    _write = pl.reg.store(out, step * 64, pl.reg.select(live, absolute, missing))
            panel = pl.set_validshape(pl.tile.reshape(out, [MERGE_ROWS, 512]), count, 512)
            pl.store(panel, [row, 128], merged)
    return merged


MHC_SOURCE = materialize_kernel_source('#include "mhc.cpp"\n', FLASH_KERNELS_DIR / "mhc.cpp")
MHC_REPLAY_SOURCE = materialize_kernel_source(
    f'#define MHC_REPLAY\n#define MHC_REPLAY_ROWS {PREFILL_MAX_TOKENS // TP_SIZE}\n#include "mhc.cpp"\n',
    FLASH_KERNELS_DIR / "mhc.cpp",
)


@pl.jit.extern(
    core_type="mixed",
    aic_source=MHC_SOURCE,
    aiv_source=MHC_SOURCE,
    dual_aiv_dispatch=True,
    include_dirs=INCLUDES,
)
def _mega_mhc(
    previous: pl.Tensor,
    residual: pl.Tensor,
    pre_mix: pl.Tensor,
    post_mix: pl.Tensor,
    residual_mix: pl.Tensor,
    function: pl.Tensor,
    scale: pl.Tensor,
    base: pl.Tensor,
    norm_weight: pl.Tensor,
    next_residual: pl.Out[pl.Tensor],
    next_pre_mix: pl.Out[pl.Tensor],
    next_post_mix: pl.Out[pl.Tensor],
    next_residual_mix: pl.Out[pl.Tensor],
    payload: pl.Out[pl.Tensor],
    normalized: pl.Out[pl.Tensor],
    workspace: pl.Out[pl.Tensor],
    scales: pl.Out[pl.Tensor],
    scale_offset: pl.Scalar[pl.INT64],
    moe_input: pl.Scalar[pl.INT64],
): ...


@pl.jit.inline(auto_scope=False)
def prefill_mega_mhc(
    previous: pl.Tensor,
    residual: pl.Tensor,
    pre_mix: pl.Tensor,
    post_mix: pl.Tensor,
    residual_mix: pl.Tensor,
    function: pl.Tensor,
    scale: pl.Tensor,
    base: pl.Tensor,
    norm_weight: pl.Tensor,
    next_residual: pl.Tensor,
    next_pre_mix: pl.Tensor,
    next_post_mix: pl.Tensor,
    next_residual_mix: pl.Tensor,
    normalized: pl.Tensor,
    payload: pl.Tensor,
    scales: pl.Tensor,
) -> pl.Scalar[pl.TASK_ID]:
    """Publish lazy HC state and normalized activations for the live rows."""
    rows = pl.tensor.dim(previous, 0)
    workspace_rows = (rows + 63) // 64 * 64
    workspace = pl.create_tensor([workspace_rows * 8 * (MIX_HC + 2)], dtype=pl.FP32)
    # FFTS notifications need all available clusters to participate.
    workers = pl.system.available_cluster_count()
    with pl.spmd(workers, sync_start=True, name_hint="mega_mhc") as ready:
        _mega_mhc(
            previous,
            residual,
            pre_mix,
            post_mix,
            residual_mix,
            function,
            scale,
            base,
            norm_weight,
            next_residual,
            next_pre_mix,
            next_post_mix,
            next_residual_mix,
            payload,
            normalized,
            workspace,
            scales,
            0,
            0,
        )
    return ready


@pl.jit.extern(
    core_type="mixed",
    aic_source=MHC_REPLAY_SOURCE,
    aiv_source=MHC_REPLAY_SOURCE,
    dual_aiv_dispatch=True,
    include_dirs=INCLUDES,
)
def _mega_mhc_replay(
    previous: pl.Tensor,
    residual: pl.Tensor,
    pre_mix: pl.Tensor,
    post_mix: pl.Tensor,
    residual_mix: pl.Tensor,
    function: pl.Tensor,
    scale: pl.Tensor,
    base: pl.Tensor,
    norm_weight: pl.Tensor,
    replay_rows: pl.Tensor,
    next_residual: pl.Out[pl.Tensor],
    next_pre_mix: pl.Out[pl.Tensor],
    next_post_mix: pl.Out[pl.Tensor],
    next_residual_mix: pl.Out[pl.Tensor],
    payload: pl.Out[pl.Tensor],
    kv_hidden: pl.Out[pl.Tensor],
    workspace: pl.Out[pl.Tensor],
    scales: pl.Out[pl.Tensor],
    q_hidden: pl.Out[pl.Tensor],
    encoder_active: pl.Scalar[pl.INT32],
    decoder_active: pl.Scalar[pl.INT32],
): ...


@pl.jit.inline(auto_scope=False)
def prefill_mega_mhc_replay(
    previous: pl.Tensor,
    residual: pl.Tensor,
    pre_mix: pl.Tensor,
    post_mix: pl.Tensor,
    residual_mix: pl.Tensor,
    function: pl.Tensor,
    scale: pl.Tensor,
    base: pl.Tensor,
    norm_weight: pl.Tensor,
    replay_rows: pl.Tensor,
    encoder_active: pl.Scalar[pl.INT32],
    decoder_active: pl.Scalar[pl.INT32],
    next_residual: pl.Tensor,
    next_pre_mix: pl.Tensor,
    next_post_mix: pl.Tensor,
    next_residual_mix: pl.Tensor,
    q_hidden: pl.Tensor,
    kv_hidden: pl.Tensor,
    payload: pl.Tensor,
    scales: pl.Tensor,
):
    """Publish KV inputs and compact BF16/MXFP8 queries and HC state at layer 20."""
    rows = pl.tensor.dim(previous, 0)
    workspace_rows = (rows + 63) // 64 * 64
    workspace = pl.create_tensor([workspace_rows * 8 * (MIX_HC + 2)], dtype=pl.FP32)
    with pl.spmd(pl.system.available_cluster_count(), sync_start=True, name_hint="mega_mhc_replay"):
        _mega_mhc_replay(
            previous,
            residual,
            pre_mix,
            post_mix,
            residual_mix,
            function,
            scale,
            base,
            norm_weight,
            replay_rows,
            next_residual,
            next_pre_mix,
            next_post_mix,
            next_residual_mix,
            payload,
            kv_hidden,
            workspace,
            scales,
            q_hidden,
            encoder_active,
            decoder_active,
        )


@pl.jit.extern(
    core_type="mixed",
    aic_source=MHC_SOURCE,
    aiv_source=MHC_SOURCE,
    dual_aiv_dispatch=True,
    include_dirs=INCLUDES,
)
def _mega_mhc_moe(
    previous: pl.Tensor,
    residual: pl.Tensor,
    pre_mix: pl.Tensor,
    post_mix: pl.Tensor,
    residual_mix: pl.Tensor,
    function: pl.Tensor,
    scale: pl.Tensor,
    base: pl.Tensor,
    norm_weight: pl.Tensor,
    moe_workspace: pl.InOut[pl.Tensor],
    next_residual: pl.Out[pl.Tensor],
    next_pre_mix: pl.Out[pl.Tensor],
    next_post_mix: pl.Out[pl.Tensor],
    next_residual_mix: pl.Out[pl.Tensor],
    normalized: pl.Out[pl.Tensor],
    workspace: pl.Out[pl.Tensor],
    payload_offset: pl.Scalar[pl.INT64],
    scale_offset: pl.Scalar[pl.INT64],
    moe_input: pl.Scalar[pl.INT64],
): ...


@pl.jit.inline(auto_scope=False)
def prefill_mega_mhc_moe(
    previous: pl.Tensor,
    residual: pl.Tensor,
    pre_mix: pl.Tensor,
    post_mix: pl.Tensor,
    residual_mix: pl.Tensor,
    function: pl.Tensor,
    scale: pl.Tensor,
    base: pl.Tensor,
    norm_weight: pl.Tensor,
    next_residual: pl.Tensor,
    next_pre_mix: pl.Tensor,
    next_post_mix: pl.Tensor,
    next_residual_mix: pl.Tensor,
    normalized: pl.Tensor,
    moe_workspace: pl.Tensor,
    payload_offset: pl.constexpr,
    scale_offset: pl.constexpr,
):
    """Write row-major MXFP8 directly into the symmetric MegaMoE input window."""
    rows = pl.tensor.dim(previous, 0)
    workspace_rows = (rows + 63) // 64 * 64
    workspace = pl.create_tensor([workspace_rows * 8 * (MIX_HC + 2)], dtype=pl.FP32)
    workers = pl.system.available_cluster_count()
    with pl.spmd(workers, sync_start=True, name_hint="mega_mhc"):
        _mega_mhc_moe(
            previous,
            residual,
            pre_mix,
            post_mix,
            residual_mix,
            function,
            scale,
            base,
            norm_weight,
            moe_workspace,
            next_residual,
            next_pre_mix,
            next_post_mix,
            next_residual_mix,
            normalized,
            workspace,
            payload_offset,
            scale_offset,
            1,
        )


@pl.jit.incore(level=pl.Level.AIV)
def _hc_pre_reduce_mix(
    partials: pl.Tensor,
    squares: pl.Tensor,
    scale: pl.Tensor,
    base: pl.Tensor,
    pre: pl.Out[pl.Tensor],
    post: pl.Out[pl.Tensor],
    mix: pl.Out[pl.Tensor],
    rows: pl.Scalar[pl.INDEX],
):
    """Reduce split-K projection and compute all three HC mixes in registers."""
    pre_flat = pl.tensor.view(pre, [1, rows * 4])
    post_flat = pl.tensor.view(post, [1, rows * 4])
    out = pl.tensor.view(mix, [rows, 16])
    bias_flat = pl.tensor.view(base, [1, MIX_HC])
    scale_flat = pl.tensor.view(scale, [1, 3])
    blocks = (rows + 3) // 4
    workers = pl.tile.get_block_num()
    worker = pl.tile.get_block_idx()
    bias = pl.reshape(
        pl.load(bias_flat, [0, 0], [1, 32], valid_shape=[1, MIX_HC], target_memory=pl.Mem.Vec), [32]
    )
    scale_values = pl.reshape(
        pl.load(scale_flat, [0, 0], [1, 8], valid_shape=[1, 3], target_memory=pl.Mem.Vec), [8]
    )
    for block in pl.range(worker, blocks, workers):
        first = block * 4
        live = pl.min(4, rows - first)
        acc = pl.load(partials, [0, first, 0], [PROJECTION_SPLITS, 4, MIX_HC], target_memory=pl.Mem.Vec)
        flat = pl.reshape(acc, [PROJECTION_SPLITS, 4 * MIX_HC])
        sums = pl.reshape(pl.tile.col_sum(flat), [4 * MIX_HC])
        square_blocks = pl.load(
            squares,
            [0, first],
            [PROJECTION_SPLITS, 8],
            valid_shape=[PROJECTION_SPLITS, 4],
            target_memory=pl.Mem.Vec,
        )
        square = pl.reshape(pl.tile.col_sum(square_blocks), [8])
        pre_values = pl.create_tile([64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
        post_values = pl.create_tile([64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
        dest = pl.create_tile([64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
        with pl.reg_scope(auto_sync=False):
            pl.reg.mem_bar("VST_VLD")
            small = pl.reg.active_mask(16, lanes=64)
            full = pl.reg.full_mask(lanes=64)
            lane = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
            col = pl.reg.bitwise_and(lane, pl.reg.broadcast(3, lanes=64, dtype=pl.UINT32), small)
            tk = pl.reg.shift_rights(lane, 2, small)
            index = pl.reg.add(pl.reg.shift_lefts(tk, 4, small), pl.reg.shift_lefts(tk, 3, small), small)
            index = pl.reg.add(index, col, small)
            post_index = pl.reg.adds(index, 4, small)
            sq = pl.reg.gather(square, tk, small)
            variance = pl.reg.adds(pl.reg.muls(sq, HC_DIM_INV, small), NORM_EPS, small)
            one = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
            inverse = pl.reg.sqrt(pl.reg.div(one, variance, small), small)
            b0 = pl.reg.gather(bias, col, small)
            b1 = pl.reg.gather(bias, pl.reg.adds(col, 4, small), small)
            s0 = pl.reg.broadcast(pl.reg.load(scale_values, 0, lanes=1), lanes=64, dtype=pl.FP32)
            s1 = pl.reg.broadcast(pl.reg.load(scale_values, 1, lanes=1), lanes=64, dtype=pl.FP32)
            v0 = pl.reg.mul(pl.reg.gather(sums, index, small), inverse, small)
            v1 = pl.reg.mul(pl.reg.gather(sums, post_index, small), inverse, small)
            pre_val = pl.reg.add(pl.reg.mul(v0, s0, small), b0, small)
            post_val = pl.reg.add(pl.reg.mul(v1, s1, small), b1, small)
            pre_neg = pl.reg.muls(pre_val, -1.0, small)
            post_neg = pl.reg.muls(post_val, -1.0, small)
            pre_exp = pl.reg.exp(pre_neg, small)
            post_exp = pl.reg.exp(post_neg, small)
            pre_denom = pl.reg.adds(pre_exp, 1.0, small)
            post_denom = pl.reg.adds(post_exp, 1.0, small)
            pre_sig = pl.reg.div(one, pre_denom, small)
            post_sig = pl.reg.div(one, post_denom, small)
            _pre = pl.reg.store(pre_values, 0, pl.reg.adds(pre_sig, HC_EPS, small), small)
            _post = pl.reg.store(post_values, 0, pl.reg.muls(post_sig, 2.0, small), small)
            inner = pl.reg.bitwise_and(lane, pl.reg.broadcast(15, lanes=64, dtype=pl.UINT32), full)
            token = pl.reg.bitwise_and(lane, pl.reg.broadcast(48, lanes=64, dtype=pl.UINT32), full)
            tk16 = pl.reg.shift_rights(lane, 4, full)
            comb_index = pl.reg.add(
                pl.reg.shift_lefts(tk16, 4, full), pl.reg.shift_lefts(tk16, 3, full), full
            )
            comb_index = pl.reg.add(comb_index, pl.reg.adds(inner, 8, full), full)
            sqw = pl.reg.gather(square, tk16, full)
            varw = pl.reg.adds(pl.reg.muls(sqw, HC_DIM_INV, full), NORM_EPS, full)
            invw = pl.reg.sqrt(pl.reg.div(one, varw, full), full)
            b2 = pl.reg.gather(bias, pl.reg.adds(inner, 8, full), full)
            s2 = pl.reg.broadcast(pl.reg.load(scale_values, 2, lanes=1), lanes=64, dtype=pl.FP32)
            raw = pl.reg.mul(pl.reg.gather(sums, comb_index, full), invw, full)
            value = pl.reg.add(pl.reg.mul(raw, s2, full), b2, full)
            colw = pl.reg.bitwise_and(inner, pl.reg.broadcast(3, lanes=64, dtype=pl.UINT32), full)
            roww = pl.reg.shift_rights(inner, 2, full)
            perm = pl.reg.add(pl.reg.add(token, pl.reg.shift_lefts(colw, 2, full), full), roww, full)
            perm1 = pl.reg.bitwise_xor(lane, pl.reg.broadcast(1, lanes=64, dtype=pl.UINT32), full)
            perm2 = pl.reg.bitwise_xor(lane, pl.reg.broadcast(2, lanes=64, dtype=pl.UINT32), full)
            maximum_pair = pl.reg.maximum(value, pl.reg.gather_lanes(value, perm1), full)
            maximum = pl.reg.maximum(maximum_pair, pl.reg.gather_lanes(maximum_pair, perm2), full)
            value = pl.reg.exp(pl.reg.sub(value, maximum, full), full)
            total_pair = pl.reg.add(value, pl.reg.gather_lanes(value, perm1), full)
            total = pl.reg.add(total_pair, pl.reg.gather_lanes(total_pair, perm2), full)
            value = pl.reg.adds(pl.reg.div(value, total, full), HC_EPS, full)
            tr = pl.reg.gather_lanes(value, perm)
            total_pair = pl.reg.add(tr, pl.reg.gather_lanes(tr, perm1), full)
            total = pl.reg.add(total_pair, pl.reg.gather_lanes(total_pair, perm2), full)
            tr = pl.reg.div(tr, pl.reg.adds(total, HC_EPS, full), full)
            cur = pl.reg.gather_lanes(tr, perm)
            for iteration, (cur,) in pl.hardware_loop(HC_SINKHORN_ITER - 1, init_values=(cur,)):
                total_pair = pl.reg.add(cur, pl.reg.gather_lanes(cur, perm1), full)
                total = pl.reg.add(total_pair, pl.reg.gather_lanes(total_pair, perm2), full)
                cur = pl.reg.div(cur, pl.reg.adds(total, HC_EPS, full), full)
                tr = pl.reg.gather_lanes(cur, perm)
                total_pair = pl.reg.add(tr, pl.reg.gather_lanes(tr, perm1), full)
                total = pl.reg.add(total_pair, pl.reg.gather_lanes(total_pair, perm2), full)
                tr = pl.reg.div(tr, pl.reg.adds(total, HC_EPS, full), full)
                cur = pl.reg.gather_lanes(tr, perm)
                cur = pl.yield_(cur)
            _mix = pl.reg.store(dest, 0, cur, full)
        pre_tile = pl.set_validshape(pl.reshape(pre_values, [1, 64]), 1, live * 4)
        pl.store(pre_tile, [0, first * 4], pre_flat)
        post_tile = pl.set_validshape(pl.reshape(post_values, [1, 64]), 1, live * 4)
        pl.store(post_tile, [0, first * 4], post_flat)
        mix_tile = pl.set_validshape(pl.reshape(dest, [4, 16]), live, 16)
        pl.store(mix_tile, [first, 0], out)

    return pre, post, mix


HC_MX_SCALE_GROUPS = D // 32


@pl.jit.inline
def _hc_quantize_native_row(
    normalized: pl.Tile[[1, D], pl.BF16, pl.Mem.Vec],
    packed: pl.Tile[[16, HC_MX_SCALE_GROUPS], pl.UINT8, pl.Mem.Vec],
    local: pl.Scalar[pl.INDEX],
):
    """Round 32-value BF16 groups upward to their E8M0 scales and store E4M3 bytes."""
    source = pl.reshape(normalized, [D])
    payload_tile = pl.create_tile([D], dtype=pl.INT8, target_memory=pl.Mem.Vec)
    payload_words = pl.reinterpret_view(payload_tile, pl.UINT32, shape=[D // 4])
    packed_flat = pl.reshape(packed, [16 * HC_MX_SCALE_GROUPS])
    with pl.reg_scope(auto_sync=False):
        pl.reg.mem_bar("VST_VLD")
        wide_mask = pl.reg.full_mask(lanes=256)
        group_mask = pl.reg.full_mask(lanes=8)
        # BF16 magnitude bits encode the upward-rounded E8M0 exponent of amax / 448.
        abs_mask = pl.reg.broadcast(32767, lanes=256, dtype=pl.UINT16)
        exp_bias = pl.reg.broadcast(993, lanes=8, dtype=pl.UINT16)
        exp_mask = pl.reg.broadcast(32640, lanes=8, dtype=pl.UINT16)
        inv_bias = pl.reg.broadcast(32512, lanes=8, dtype=pl.UINT16)
        for batch in pl.hardware_loop(D // 256):
            values = pl.reg.load(source, batch * 256, lanes=256)
            bits = pl.reg.interpret_cast(values, dtype=pl.UINT16)
            magnitude = pl.reg.bitwise_and(bits, abs_mask, wide_mask)
            maxima = pl.reg.reduce_max(magnitude, wide_mask, group_size=32)
            bounded = pl.reg.maximums(maxima, 14433, group_mask)
            exponent = pl.reg.sub(bounded, exp_bias, group_mask)
            shared = pl.reg.bitwise_and(exponent, exp_mask, group_mask)
            inv = pl.reg.sub(inv_bias, shared, group_mask)
            reciprocal = pl.reg.interpret_cast(pl.reg.group_broadcast(inv, lanes=256), dtype=pl.BF16)
            scaled = pl.reg.mul(values, reciprocal)
            wide = pl.reg.convert(scaled, dtype=pl.FP32)
            fp8 = pl.reg.convert(wide, dtype=pl.FP8E4M3FN, rounding="R", saturate=False)
            words = pl.reg.interpret_cast(fp8, dtype=pl.UINT32)
            _payload = pl.reg.store(payload_words, batch * 64, words)
            code = pl.reg.shift_rights(shared, 7, group_mask)
            byte_codes = pl.reg.convert(code, dtype=pl.UINT8, saturate=False)
            _codes = pl.reg.store(packed_flat, local * HC_MX_SCALE_GROUPS + batch * 8, byte_codes, group_mask)
    return pl.reshape(payload_tile, [1, D])


@pl.jit.inline
def _hc_collapse_rows(
    x_hc: pl.Tensor,
    pre_mix: pl.Tensor,
    output: pl.Tensor,
    norm_weight: pl.Tensor,
    raw_output: pl.Tensor,
    active_rows: pl.Scalar[pl.INDEX],
    worker_limit: pl.constexpr,
    row_tile: pl.constexpr,
    store_raw: pl.constexpr,
):
    """Normalize the BF16 collapse and optionally retain the raw collapse."""
    tokens = pl.tensor.dim(x_hc, 0)
    x_flat = pl.reshape(x_hc, [tokens, HC_DIM])
    mix_flat = pl.reshape(pre_mix, [1, tokens * HC_MULT])
    work_rows = tokens
    workers = pl.min(
        (work_rows + row_tile - 1) // row_tile, pl.min(worker_limit, pl.system.available_aiv_count())
    )
    with pl.spmd(
        pl.max(workers, 1),
        name_hint="hc_collapse_norm",
        allow_early_resolve=True,
    ):
        block = pl.tile.get_block_idx()
        gamma = pl.load(norm_weight, [0], [D], target_memory=pl.Mem.Vec)
        for start in pl.range(block * row_tile, tokens, pl.tile.get_block_num() * row_tile):
            rows = pl.min(row_tile, tokens - start)
            mix = pl.load(
                mix_flat,
                [0, start * HC_MULT],
                [1, MIX_PAD],
                valid_shape=[1, rows * HC_MULT],
                target_memory=pl.MemorySpace.Vec,
            )
            for local in pl.pipeline(rows, stage=2):
                row = start + local
                source = pl.load(x_flat, [row, 0], [1, HC_DIM], target_memory=pl.MemorySpace.Vec)
                source = pl.reshape(source, [HC_DIM])
                collapsed = pl.create_tile([D], dtype=pl.BF16, target_memory=pl.MemorySpace.Vec)
                with pl.reg_scope():
                    full = pl.reg.full_mask(lanes=64)
                    mix0 = pl.reg.load(mix, offset=local * HC_MULT, lanes=1)
                    mix1 = pl.reg.load(mix, offset=local * HC_MULT + 1, lanes=1)
                    mix2 = pl.reg.load(mix, offset=local * HC_MULT + 2, lanes=1)
                    mix3 = pl.reg.load(mix, offset=local * HC_MULT + 3, lanes=1)
                    p0 = pl.reg.broadcast(mix0, lanes=64, dtype=pl.FP32)
                    p1 = pl.reg.broadcast(mix1, lanes=64, dtype=pl.FP32)
                    p2 = pl.reg.broadcast(mix2, lanes=64, dtype=pl.FP32)
                    p3 = pl.reg.broadcast(mix3, lanes=64, dtype=pl.FP32)
                    for chunk in pl.hardware_loop(D // 64):
                        offset = chunk * 64
                        stream0 = pl.reg.convert(pl.reg.load(source, offset=offset, lanes=64), dtype=pl.FP32)
                        x0 = pl.reg.mul(stream0, p0, full)
                        stream1 = pl.reg.convert(
                            pl.reg.load(source, offset=D + offset, lanes=64), dtype=pl.FP32
                        )
                        x1 = pl.reg.mul(stream1, p1, full)
                        stream2 = pl.reg.convert(
                            pl.reg.load(source, offset=2 * D + offset, lanes=64), dtype=pl.FP32
                        )
                        x2 = pl.reg.mul(stream2, p2, full)
                        stream3 = pl.reg.convert(
                            pl.reg.load(source, offset=3 * D + offset, lanes=64), dtype=pl.FP32
                        )
                        x3 = pl.reg.mul(stream3, p3, full)
                        value = pl.reg.add(pl.reg.add(pl.reg.add(x0, x1, full), x2, full), x3, full)
                        rounded = pl.reg.convert(value, dtype=pl.BF16, rounding="R", saturate=False)
                        _stored = pl.reg.store(collapsed, offset=offset, value=rounded, mask=full)
                collapsed = pl.reshape(collapsed, [1, D])
                if store_raw:
                    pl.store(collapsed, [row, 0], raw_output)
                if row < active_rows:
                    normalized = _rms_norm_rows(collapsed, gamma, D, 1, D * 4 // 5)
                    normalized = pl.reshape(normalized, [1, D])
                    pl.store(normalized, [row, 0], output)
                else:
                    zero = pl.tile.full([1, D], dtype=pl.BF16, value=0.0)
                    pl.store(zero, [row, 0], output)
                    if store_raw:
                        pl.store(zero, [row, 0], raw_output)
    return output


@pl.jit.inline(auto_scope=False)
def prefill_hc_head_norm(
    x_hc: pl.Tensor,
    pre_mix: pl.Tensor,
    norm_weight: pl.Tensor[[D], pl.BF16],
    output: pl.Tensor,
    worker_limit: pl.constexpr,
):
    """Collapse HC streams and normalize their rounded BF16 values."""
    tokens = pl.tensor.dim(x_hc, 0)
    return _hc_collapse_rows(
        x_hc,
        pre_mix,
        output,
        norm_weight,
        output,
        tokens,
        worker_limit,
        PRE_NORM_T_TILE,
        store_raw=False,
    )


@pl.jit.inline
def zero_bf16_padding(x: pl.Tensor, valid_rows: pl.Scalar[pl.INT32]):
    """Zero padding rows beyond the local active token count."""
    tokens = pl.tensor.dim(x, 0)
    if tokens > 0 and valid_rows < tokens:
        tiles = (tokens - valid_rows + PADDING_ROW_TILE - 1) // PADDING_ROW_TILE
        workers = pl.min(pl.min(tiles, 32), pl.system.available_aiv_count())
        for worker in pl.spmd(workers, name_hint="zero_bf16_padding"):
            for first in pl.range(valid_rows + worker * PADDING_ROW_TILE, tokens, workers * PADDING_ROW_TILE):
                if first + PADDING_ROW_TILE <= tokens:
                    x[first : first + PADDING_ROW_TILE, 0:D] = pl.full(
                        [PADDING_ROW_TILE, D], dtype=pl.BF16, value=0.0
                    )
                else:
                    for row in pl.range(pl.max(first, valid_rows), tokens):
                        x[row : row + 1, 0:D] = pl.full([1, D], dtype=pl.BF16, value=0.0)


@pl.jit.incore
def _hc_capture(
    row_indices: pl.Tensor,
    residual: pl.InOut[pl.Tensor[[T_DYN, HC_MULT * D], pl.BF16]],
    captured: pl.InOut[pl.Tensor[[T_DYN, 3 * D], pl.BF16]],
    active_rows: pl.Scalar[pl.INT32],
    column: pl.Scalar[pl.INT32],
    launch_rows: pl.Scalar[pl.INDEX],
    clear_suffix: pl.constexpr,
    indexed: pl.constexpr,
):
    """Average the four BF16 residual streams into one captured column."""
    block = pl.tile.get_block_idx()
    workers = pl.tile.get_block_num()
    block_rows = (active_rows + workers - 1) // workers
    first = pl.min(block * block_rows, active_rows)
    last = pl.min(first + block_rows, active_rows)
    for row in pl.pipeline(first, last, 1, stage=2):
        source = row
        if indexed:
            source = pl.cast(pl.read(row_indices, [row]), pl.INDEX)
        view = pl.load(residual, [source, 0], [1, HC_MULT * D], target_memory=pl.Mem.Vec)
        inputs = pl.reshape(view, [HC_MULT * D])
        mean = pl.create_tile([D], dtype=pl.BF16, target_memory=pl.Mem.Vec)
        with pl.reg_scope():
            mask = pl.reg.full_mask(lanes=LANES)
            for part in pl.hardware_loop(D // LANES):
                offset = part * LANES
                x0 = pl.reg.convert(pl.reg.load(inputs, offset, lanes=LANES), dtype=pl.FP32)
                x1 = pl.reg.convert(pl.reg.load(inputs, D + offset, lanes=LANES), dtype=pl.FP32)
                x2 = pl.reg.convert(pl.reg.load(inputs, 2 * D + offset, lanes=LANES), dtype=pl.FP32)
                x3 = pl.reg.convert(pl.reg.load(inputs, 3 * D + offset, lanes=LANES), dtype=pl.FP32)
                total = pl.reg.add(x0, x1, mask)
                total = pl.reg.add(total, x2, mask)
                total = pl.reg.add(total, x3, mask)
                average = pl.reg.muls(total, 0.25, mask)
                bf16 = pl.reg.convert(average, dtype=pl.BF16, rounding="R", saturate=False)
                _stored = pl.reg.store(mean, offset, bf16, mask)
        pl.store(pl.reshape(mean, [1, D]), [row, column], captured)
    if clear_suffix:
        for row in pl.range(active_rows + block, launch_rows, workers):
            zero = pl.tile.full([1, D], dtype=pl.BF16, value=0.0)
            pl.store(zero, [row, column], captured)
    return residual, captured


@pl.jit.inline(auto_scope=False)
def prefill_hc_capture_indexed(
    residual: pl.Tensor,
    captured: pl.Tensor,
    row_indices: pl.Tensor,
    active_rows: pl.Scalar[pl.INT32],
    column: pl.Scalar[pl.INT32],
):
    """Capture the selected residual rows in compact order."""
    launch_rows = pl.cast(active_rows, pl.INDEX)
    workers = pl.max(1, pl.min(launch_rows, pl.system.available_aiv_count()))
    with pl.spmd(workers, name_hint="hc_capture_indexed"):
        _hc_capture(row_indices, residual, captured, active_rows, column, launch_rows, False, True)


@pl.jit.inline
def prefill_hc_post(
    x: pl.Tensor,
    residual: pl.Tensor,
    post: pl.Tensor,
    comb: pl.Tensor,
    output: pl.Tensor,
    width: pl.constexpr,
    deps: pl.Array[2, pl.TASK_ID],
    dep_count: pl.constexpr,
):
    """Accumulate HC_MULT post in FP32 and store the residual in BF16."""
    tokens = pl.tensor.dim(x, 0)
    post = pl.reshape(post, [tokens, HC_MULT])
    comb = pl.reshape(comb, [tokens, HC_MULT * HC_MULT])
    residual = pl.reshape(residual, [tokens * HC_MULT, D])
    out = pl.reshape(output, [tokens * HC_MULT, D])
    tiles = tokens * (D // width)
    workers = pl.min(tiles, pl.system.available_aiv_count())
    with pl.spmd(workers, name_hint="hc_post", deps=[deps[i] for i in range(dep_count)]):
        block = pl.tile.get_block_idx()
        block_tiles = (tiles + workers - 1) // workers
        # Give idle workers an empty pipeline range, including its stage-2 tail.
        first = pl.min(block * block_tiles, tiles)
        last = pl.min(first + block_tiles, tiles)
        for work in pl.pipeline(first, last, 1, stage=2):
            row = work % tokens
            col = work // tokens * width
            value = pl.reshape(pl.load(x, [row, col], [1, width], target_memory=pl.Mem.Vec), [width])
            streams = pl.load(residual, [row * HC_MULT, col], [HC_MULT, width], target_memory=pl.Mem.Vec)
            streams = pl.reshape(streams, [HC_MULT * width])
            mix = pl.reshape(
                pl.load(comb, [row, 0], [1, HC_MULT * HC_MULT], target_memory=pl.Mem.Vec), [HC_MULT * HC_MULT]
            )
            weights = pl.load(post, [row, 0], [1, 8], valid_shape=[1, HC_MULT], target_memory=pl.Mem.Vec)
            weights = pl.reshape(weights, [8])
            result = pl.create_tile([HC_MULT * width], dtype=pl.BF16, target_memory=pl.Mem.Vec)
            with pl.reg_scope():
                mask = pl.reg.full_mask(lanes=LANES)
                p0 = pl.reg.broadcast(pl.reg.load(weights, 0, lanes=1), lanes=LANES, dtype=pl.FP32)
                c00 = pl.reg.broadcast(pl.reg.load(mix, 0, lanes=1), lanes=LANES, dtype=pl.FP32)
                c10 = pl.reg.broadcast(pl.reg.load(mix, 4, lanes=1), lanes=LANES, dtype=pl.FP32)
                c20 = pl.reg.broadcast(pl.reg.load(mix, 8, lanes=1), lanes=LANES, dtype=pl.FP32)
                c30 = pl.reg.broadcast(pl.reg.load(mix, 12, lanes=1), lanes=LANES, dtype=pl.FP32)
                p1 = pl.reg.broadcast(pl.reg.load(weights, 1, lanes=1), lanes=LANES, dtype=pl.FP32)
                c01 = pl.reg.broadcast(pl.reg.load(mix, 1, lanes=1), lanes=LANES, dtype=pl.FP32)
                c11 = pl.reg.broadcast(pl.reg.load(mix, 5, lanes=1), lanes=LANES, dtype=pl.FP32)
                c21 = pl.reg.broadcast(pl.reg.load(mix, 9, lanes=1), lanes=LANES, dtype=pl.FP32)
                c31 = pl.reg.broadcast(pl.reg.load(mix, 13, lanes=1), lanes=LANES, dtype=pl.FP32)
                p2 = pl.reg.broadcast(pl.reg.load(weights, 2, lanes=1), lanes=LANES, dtype=pl.FP32)
                c02 = pl.reg.broadcast(pl.reg.load(mix, 2, lanes=1), lanes=LANES, dtype=pl.FP32)
                c12 = pl.reg.broadcast(pl.reg.load(mix, 6, lanes=1), lanes=LANES, dtype=pl.FP32)
                c22 = pl.reg.broadcast(pl.reg.load(mix, 10, lanes=1), lanes=LANES, dtype=pl.FP32)
                c32 = pl.reg.broadcast(pl.reg.load(mix, 14, lanes=1), lanes=LANES, dtype=pl.FP32)
                p3 = pl.reg.broadcast(pl.reg.load(weights, 3, lanes=1), lanes=LANES, dtype=pl.FP32)
                c03 = pl.reg.broadcast(pl.reg.load(mix, 3, lanes=1), lanes=LANES, dtype=pl.FP32)
                c13 = pl.reg.broadcast(pl.reg.load(mix, 7, lanes=1), lanes=LANES, dtype=pl.FP32)
                c23 = pl.reg.broadcast(pl.reg.load(mix, 11, lanes=1), lanes=LANES, dtype=pl.FP32)
                c33 = pl.reg.broadcast(pl.reg.load(mix, 15, lanes=1), lanes=LANES, dtype=pl.FP32)
                for part in pl.hardware_loop(width // LANES):
                    i = part * LANES
                    activation = pl.reg.convert(pl.reg.load(value, i, lanes=LANES), dtype=pl.FP32)
                    r0 = pl.reg.convert(pl.reg.load(streams, i, lanes=LANES), dtype=pl.FP32)
                    r1 = pl.reg.convert(pl.reg.load(streams, width + i, lanes=LANES), dtype=pl.FP32)
                    r2 = pl.reg.convert(pl.reg.load(streams, 2 * width + i, lanes=LANES), dtype=pl.FP32)
                    r3 = pl.reg.convert(pl.reg.load(streams, 3 * width + i, lanes=LANES), dtype=pl.FP32)
                    acc0 = pl.reg.mul(activation, p0, mask)
                    acc0 = pl.reg.mula(acc0, r0, c00, mask)
                    acc0 = pl.reg.mula(acc0, r1, c10, mask)
                    acc0 = pl.reg.mula(acc0, r2, c20, mask)
                    acc0 = pl.reg.mula(acc0, r3, c30, mask)
                    bf0 = pl.reg.convert(acc0, dtype=pl.BF16, rounding="R", saturate=False)
                    _store0 = pl.reg.store(result, 0 * width + i, bf0, mask)
                    acc1 = pl.reg.mul(activation, p1, mask)
                    acc1 = pl.reg.mula(acc1, r0, c01, mask)
                    acc1 = pl.reg.mula(acc1, r1, c11, mask)
                    acc1 = pl.reg.mula(acc1, r2, c21, mask)
                    acc1 = pl.reg.mula(acc1, r3, c31, mask)
                    bf1 = pl.reg.convert(acc1, dtype=pl.BF16, rounding="R", saturate=False)
                    _store1 = pl.reg.store(result, 1 * width + i, bf1, mask)
                    acc2 = pl.reg.mul(activation, p2, mask)
                    acc2 = pl.reg.mula(acc2, r0, c02, mask)
                    acc2 = pl.reg.mula(acc2, r1, c12, mask)
                    acc2 = pl.reg.mula(acc2, r2, c22, mask)
                    acc2 = pl.reg.mula(acc2, r3, c32, mask)
                    bf2 = pl.reg.convert(acc2, dtype=pl.BF16, rounding="R", saturate=False)
                    _store2 = pl.reg.store(result, 2 * width + i, bf2, mask)
                    acc3 = pl.reg.mul(activation, p3, mask)
                    acc3 = pl.reg.mula(acc3, r0, c03, mask)
                    acc3 = pl.reg.mula(acc3, r1, c13, mask)
                    acc3 = pl.reg.mula(acc3, r2, c23, mask)
                    acc3 = pl.reg.mula(acc3, r3, c33, mask)
                    bf3 = pl.reg.convert(acc3, dtype=pl.BF16, rounding="R", saturate=False)
                    _store3 = pl.reg.store(result, 3 * width + i, bf3, mask)
            pl.store(pl.reshape(result, [HC_MULT, width]), [row * HC_MULT, col], out)
    return output


@pl.jit.inline
def _hc_norm_pair(
    source: pl.Tile[[2, D], pl.BF16, pl.Mem.Vec],
    gamma: pl.Tile[[D], pl.BF16, pl.Mem.Vec],
):
    """Normalize two BF16 rows while sharing each gamma vector."""
    x = pl.reshape(source, [2 * D])
    out = pl.create_tile([2 * D], dtype=pl.BF16, target_memory=pl.Mem.Vec)
    with pl.reg_scope(auto_sync=False):
        pl.reg.mem_bar("VST_VLD")
        full = pl.reg.full_mask(lanes=64)
        zero = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
        for part, (sum0, sum1) in pl.hardware_loop(D // 64, init_values=(zero, zero)):
            a = pl.reg.convert(pl.reg.load(x, part * 64, lanes=64), dtype=pl.FP32)
            b = pl.reg.convert(pl.reg.load(x, D + part * 64, lanes=64), dtype=pl.FP32)
            sum0 = pl.reg.mula(sum0, a, a, full)
            sum1 = pl.reg.mula(sum1, b, b, full)
            sum0, sum1 = pl.yield_(sum0, sum1)
        total0 = pl.reg.broadcast(pl.reg.reduce_sum(sum0, full, reassoc=True), lanes=64, dtype=pl.FP32)
        total1 = pl.reg.broadcast(pl.reg.reduce_sum(sum1, full, reassoc=True), lanes=64, dtype=pl.FP32)
        variance0 = pl.reg.adds(pl.reg.muls(total0, 1.0 / D, full), NORM_EPS, full)
        variance1 = pl.reg.adds(pl.reg.muls(total1, 1.0 / D, full), NORM_EPS, full)
        one = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
        inv0 = pl.reg.sqrt(pl.reg.div(one, variance0, full), full)
        inv1 = pl.reg.sqrt(pl.reg.div(one, variance1, full), full)
        for part in pl.hardware_loop(D // 64):
            offset = part * 64
            value0 = pl.reg.convert(pl.reg.load(x, offset, lanes=64), dtype=pl.FP32)
            value1 = pl.reg.convert(pl.reg.load(x, D + offset, lanes=64), dtype=pl.FP32)
            weight = pl.reg.convert(pl.reg.load(gamma, offset, lanes=64), dtype=pl.FP32)
            scaled0 = pl.reg.mul(pl.reg.mul(value0, inv0, full), weight, full)
            scaled1 = pl.reg.mul(pl.reg.mul(value1, inv1, full), weight, full)
            _w0 = pl.reg.store(
                out, offset, pl.reg.convert(scaled0, dtype=pl.BF16, rounding="R", saturate=False), full
            )
            _w1 = pl.reg.store(
                out, D + offset, pl.reg.convert(scaled1, dtype=pl.BF16, rounding="R", saturate=False), full
            )
    return pl.reshape(out, [2, D])


@pl.jit.incore(level=pl.Level.AIV)
def _hc_pre_apply_norm_quant(
    x: pl.Tensor,
    incoming: pl.Tensor,
    weight: pl.Tensor,
    norm: pl.Out[pl.Tensor],
    payload: pl.Out[pl.Tensor],
    scales: pl.Out[pl.Tensor],
    row_tile: pl.Scalar[pl.INDEX],
    identity_mix: pl.Scalar[pl.BOOL],
):
    """Fuse BF16 collapse, paired RMS normalization and native MXFP8 quantization."""
    rows = pl.tensor.dim(x, 0)
    input_flat = pl.tensor.view(x, [rows, HC_DIM])
    coeff_flat = pl.tensor.view(incoming, [1, rows * HC_MULT])
    blocks = (rows + row_tile - 1) // row_tile
    workers = pl.tile.get_block_num()
    worker = pl.tile.get_block_idx()
    gamma = pl.load(weight, [0], [D], target_memory=pl.Mem.Vec)
    for block in pl.range(worker, blocks, workers):
        first = block * row_tile
        live = pl.min(row_tile, rows - first)
        packed = pl.tile.full([16, HC_MX_SCALE_GROUPS], dtype=pl.UINT8, value=0)
        for pair in pl.range((live + 1) // 2):
            row = first + pair * 2
            pair_rows = pl.min(2, rows - row)
            source_tile = pl.load(
                input_flat, [row, 0], [2, HC_DIM], valid_shape=[pair_rows, HC_DIM], target_memory=pl.Mem.Vec
            )
            source_padded = pl.tile.fillpad_inplace(source_tile, pad_value=pl.PadValue.zero)
            source_full = pl.set_validshape(source_padded, 2, HC_DIM)
            source = pl.reshape(source_full, [2 * HC_DIM])
            coeff_tile = pl.load(
                coeff_flat,
                [0, row * HC_MULT],
                [1, 8],
                valid_shape=[1, pair_rows * HC_MULT],
                target_memory=pl.Mem.Vec,
            )
            coeff_padded = pl.tile.fillpad_inplace(coeff_tile, pad_value=pl.PadValue.zero)
            coeff_full = pl.set_validshape(coeff_padded, 1, 8)
            coeff = pl.reshape(coeff_full, [8])
            if identity_mix:
                for stream in pl.unroll(2):
                    pl.tile.write(coeff, [stream * 4], 1.0)
                    for branch in pl.unroll(1, 4):
                        pl.tile.write(coeff, [stream * 4 + branch], 0.0)
            collapsed = pl.create_tile([2 * D], dtype=pl.BF16, target_memory=pl.Mem.Vec)
            with pl.reg_scope(auto_sync=False):
                pl.reg.mem_bar("VST_VLD")
                full = pl.reg.full_mask(lanes=64)
                for j in pl.hardware_loop(2):
                    c0 = pl.reg.broadcast(pl.reg.load(coeff, j * 4, lanes=1), lanes=64, dtype=pl.FP32)
                    c1 = pl.reg.broadcast(pl.reg.load(coeff, j * 4 + 1, lanes=1), lanes=64, dtype=pl.FP32)
                    c2 = pl.reg.broadcast(pl.reg.load(coeff, j * 4 + 2, lanes=1), lanes=64, dtype=pl.FP32)
                    c3 = pl.reg.broadcast(pl.reg.load(coeff, j * 4 + 3, lanes=1), lanes=64, dtype=pl.FP32)
                    for k in pl.hardware_loop(D // 64):
                        offset = j * HC_DIM + k * 64
                        v0 = pl.reg.convert(pl.reg.load(source, offset, lanes=64), dtype=pl.FP32)
                        v1 = pl.reg.convert(pl.reg.load(source, offset + D, lanes=64), dtype=pl.FP32)
                        v2 = pl.reg.convert(pl.reg.load(source, offset + 2 * D, lanes=64), dtype=pl.FP32)
                        v3 = pl.reg.convert(pl.reg.load(source, offset + 3 * D, lanes=64), dtype=pl.FP32)
                        acc = pl.reg.mul(v0, c0, full)
                        acc = pl.reg.mula(acc, v1, c1, full)
                        acc = pl.reg.mula(acc, v2, c2, full)
                        acc = pl.reg.mula(acc, v3, c3, full)
                        bf = pl.reg.convert(acc, dtype=pl.BF16, rounding="R", saturate=False)
                        _v = pl.reg.store(collapsed, j * D + k * 64, bf, full)
            norm_rows = _hc_norm_pair(pl.reshape(collapsed, [2, D]), gamma)
            norm_live = pl.set_validshape(norm_rows, pair_rows, D)
            pl.store(norm_live, [row, 0], norm)
            first_norm = norm_rows[0:1, :]
            first_payload = _hc_quantize_native_row(first_norm, packed, pair * 2)
            pl.store(pl.reinterpret_view(first_payload, pl.FP8E4M3FN), [row, 0], payload)
            if pair_rows == 2:
                second_norm = norm_rows[1:2, :]
                second_payload = _hc_quantize_native_row(second_norm, packed, pair * 2 + 1)
                pl.store(pl.reinterpret_view(second_payload, pl.FP8E4M3FN), [row + 1, 0], payload)
        bytes_2d = pl.reshape(packed, [1, 16 * HC_MX_SCALE_GROUPS])
        scratch = pl.create_tile([1, 64 + HC_MX_SCALE_GROUPS], dtype=pl.UINT8)
        zz = pl.tmov_x2zz(bytes_2d, scratch, group_axis=1, dst_rows=16, dst_cols=HC_MX_SCALE_GROUPS)
        flat_codes = pl.reshape(zz, [D // 64 * 32])
        pairs = pl.reinterpret_view(flat_codes, pl.INT16, shape=[D // 64, 16])
        band = pl.set_validshape(pairs, D // 64, live)
        pl.store(band, [0, first], scales)

    return norm, payload, scales


@pl.jit.incore(level=pl.Level.AIC)
def _hc_pre_projection_aic(
    weight: pl.Tensor,
    partials: pl.Out[pl.Tensor],
    row_blocks: pl.Scalar[pl.INDEX],
    row_tile: pl.constexpr,
    slots: pl.constexpr,
):
    """Consume the shared L1 activation ring with double-buffered L0 panels."""
    worker = pl.tile.get_block_idx()
    workers = pl.tile.get_block_num()
    pitch = row_blocks * row_tile
    partial_flat = pl.tensor.view(partials, [PROJECTION_SPLITS * pitch, MIX_HC])
    for work in pl.range(worker, row_blocks * PROJECTION_SPLITS, workers):
        row = work % row_blocks * row_tile
        split = work // row_blocks
        k_base = split * (HC_DIM // PROJECTION_SPLITS)
        for slot in pl.unroll(slots):
            pl.system.set_intra_block(pl.cast(slot, pl.INT32), pipe=pl.PipeType.MTE1)
            pl.system.set_intra_block(pl.cast(slot + 16, pl.INT32), pipe=pl.PipeType.MTE1)
        acc = pl.tile.create([row_tile, MIX_PAD], pl.FP32, target_memory=pl.Mem.Acc, compact=True)
        for stage in pl.range(HC_DIM // PROJECTION_SPLITS // PROJECTION_K_TILE):
            slot = stage % slots
            w_slot = stage % 2
            # The native weight ring is independent of the AIV activation ring.
            if stage >= 2:
                pl.system.wait_flag(
                    pl.PipeType.MTE1, pl.PipeType.MTE2, w_slot + 4, core_type=pl.KernelType.AIC
                )
            weights: pl.Tile[
                [32, PROJECTION_K_TILE],
                pl.FP32,
                pl.MemRef("hc_projection_weight", slots=2)[w_slot],
                pl.Mem.Mat,
            ] = pl.load(
                weight,
                [0, k_base + stage * PROJECTION_K_TILE],
                [32, PROJECTION_K_TILE],
                valid_shape=[24, PROJECTION_K_TILE],
                target_memory=pl.Mem.Mat,
            )
            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, w_slot + 4, core_type=pl.KernelType.AIC)
            activation: pl.Tile[
                [row_tile, PROJECTION_K_TILE],
                pl.FP32,
                pl.MemRef("hc_projection_l1", slots=slots)[slot],
                pl.Mem.Mat,
            ] = pl.tile.create([row_tile, PROJECTION_K_TILE], pl.FP32, target_memory=pl.Mem.Mat)
            transposed = pl.tile.transpose_view(weights)
            pl.system.wait_intra_block(pl.cast(slot + slots, pl.INT32), pipe=pl.PipeType.MTE1)
            pl.system.wait_intra_block(pl.cast(slot + slots + 16, pl.INT32), pipe=pl.PipeType.MTE1)
            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, w_slot + 4, core_type=pl.KernelType.AIC)
            for inner in pl.range(PROJECTION_K_TILE // PROJECTION_L0_K_TILE):
                l0_slot = inner % 2
                if stage > 0 or inner >= 2:
                    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, l0_slot, core_type=pl.KernelType.AIC)
                left: pl.Tile[
                    [row_tile, PROJECTION_L0_K_TILE],
                    pl.FP32,
                    pl.MemRef("hc_projection_left", slots=2)[l0_slot],
                    pl.Mem.Left,
                ] = pl.tile.extract(
                    activation,
                    0,
                    inner * PROJECTION_L0_K_TILE,
                    [row_tile, PROJECTION_L0_K_TILE],
                    target_memory=pl.Mem.Left,
                )
                right: pl.Tile[
                    [PROJECTION_L0_K_TILE, MIX_PAD],
                    pl.FP32,
                    pl.MemRef("hc_projection_right", slots=2)[l0_slot],
                    pl.Mem.Right,
                ] = pl.tile.extract(
                    transposed,
                    inner * PROJECTION_L0_K_TILE,
                    0,
                    [PROJECTION_L0_K_TILE, MIX_PAD],
                    target_memory=pl.Mem.Right,
                )
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, l0_slot, core_type=pl.KernelType.AIC)
                if inner == PROJECTION_K_TILE // PROJECTION_L0_K_TILE - 1:
                    if stage + slots < (HC_DIM // PROJECTION_SPLITS // PROJECTION_K_TILE):
                        pl.system.set_intra_block(pl.cast(slot, pl.INT32), pipe=pl.PipeType.MTE1)
                        pl.system.set_intra_block(pl.cast(slot + 16, pl.INT32), pipe=pl.PipeType.MTE1)
                    if stage + 2 < (HC_DIM // PROJECTION_SPLITS // PROJECTION_K_TILE):
                        pl.system.set_flag(
                            pl.PipeType.MTE1, pl.PipeType.MTE2, w_slot + 4, core_type=pl.KernelType.AIC
                        )
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, l0_slot, core_type=pl.KernelType.AIC)
                acc = pl.tile.matmul_acc(
                    acc, left, right, init_cond=(stage == 0 and inner == 0), tf32_mode="round_even"
                )
                if stage < (HC_DIM // PROJECTION_SPLITS // PROJECTION_K_TILE) - 1 or inner < 2:
                    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, l0_slot, core_type=pl.KernelType.AIC)
        pl.system.set_flag(pl.PipeType.M, pl.PipeType.FIX, 7, core_type=pl.KernelType.AIC)
        pl.system.wait_flag(pl.PipeType.M, pl.PipeType.FIX, 7, core_type=pl.KernelType.AIC)
        output = pl.set_validshape(acc, row_tile, MIX_HC)
        pl.store(output, [split * pitch + row, 0], partial_flat)
        pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, 7, core_type=pl.KernelType.AIC)
        pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, 7, core_type=pl.KernelType.AIC)
        # Drain PIPE_FIX stores to GM before kernel exit and before reusing the L0/L1 ring.
        pl.system.barrier(pipe=pl.PipeType.ALL, core_type=pl.KernelType.AIC)
    return partials


@pl.jit.inline
def _hc_pre_projection_convert(
    flat: pl.Tile[[lane_rows * PROJECTION_K_TILE], pl.BF16, pl.Mem.Vec],
    packed: pl.Tile[
        [lane_rows, 2 * PROJECTION_K_TILE],
        pl.BF16,
        pl.Mem.Vec,
        pl.TileView(
            blayout=pl.TileLayout.col_major,
            slayout=pl.TileLayout.row_major,
            fractal=512,
            compact=pl.CompactMode.row_plus_one,
        ),
    ],
    sums: pl.Tile[[lane_rows], pl.FP32, pl.Mem.Vec],
    lane_rows: pl.constexpr,
):
    """Write FP32 NZ bytes through a padded BF16 carrier and accumulate row squares."""
    with pl.reg_scope(auto_sync=False):
        pl.reg.mem_bar("VST_VLD")
        full = pl.reg.full_mask(lanes=64)
        single = pl.reg.full_mask(lanes=1)
        zero = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
        for local in pl.hardware_loop(lane_rows):
            for part, (square,) in pl.hardware_loop(PROJECTION_K_TILE // LANES, init_values=(zero,)):
                offset = local * PROJECTION_K_TILE + part * LANES
                b16 = pl.reg.load(flat, offset, lanes=64)
                wide = pl.reg.convert(b16, dtype=pl.FP32)
                carrier = pl.reg.interpret_cast(wide, dtype=pl.BF16)
                nz_offset = part * 128 * (lane_rows + 1) + local * 16
                _written = pl.reg.store(packed, nz_offset, carrier, block_stride=lane_rows + 1)
                square = pl.reg.mula(square, wide, wide, full)
                square = pl.yield_(square)
            sum_value = pl.reg.reduce_sum(square, full, reassoc=True)
            old = pl.reg.load(sums, local, lanes=1)
            total = pl.reg.add(old, sum_value, single)
            _sum = pl.reg.store(sums, local, total, single)


@pl.jit.incore(level=pl.Level.AIV)
def _hc_pre_projection_aiv(
    x: pl.Tensor,
    squares: pl.Out[pl.Tensor],
    row_blocks: pl.Scalar[pl.INDEX],
    lane_rows: pl.constexpr,
    slots: pl.constexpr,
):
    """Prefetch BF16 panels and stream padded NZ bytes into the shared L1 ring."""
    pl.func_attr({"split_aiv": True, "dual_aiv_dispatch": True})
    worker = pl.tile.get_block_idx()
    workers = pl.tile.get_block_num()
    lane = pl.tile.get_subblock_idx()
    rows = pl.tensor.dim(x, 0)
    for work in pl.range(worker, row_blocks * PROJECTION_SPLITS, workers):
        first = work % row_blocks * (2 * lane_rows)
        split = work // row_blocks
        k = split * (HC_DIM // PROJECTION_SPLITS)
        real_row = first + lane * lane_rows
        row = pl.min(real_row, rows - 1)
        active = pl.min(lane_rows, rows - row)
        row_square = pl.tile.full([1, lane_rows], dtype=pl.FP32, value=0.0)
        sums = pl.reshape(row_square, [lane_rows])
        flat_x = pl.tensor.view(x, [rows, HC_DIM])
        for preload in pl.unroll(slots):
            raw_pre: pl.Tile[
                [lane_rows, PROJECTION_K_TILE],
                pl.BF16,
                pl.MemRef("hc_projection_raw", slots=slots)[preload],
                pl.Mem.Vec,
            ] = pl.load(
                flat_x,
                [row, k + preload * PROJECTION_K_TILE],
                [lane_rows, PROJECTION_K_TILE],
                valid_shape=[active, PROJECTION_K_TILE],
                target_memory=pl.Mem.Vec,
            )
            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, preload)
        # Fixed NZ buffers retain their RowPlusOne physical view after K-loop unrolling.
        packed0: pl.Tile[
            [lane_rows, 2 * PROJECTION_K_TILE],
            pl.BF16,
            pl.MemRef("hc_projection_nz", slots=2)[0],
            pl.Mem.Vec,
            pl.TileView(
                blayout=pl.TileLayout.col_major,
                slayout=pl.TileLayout.row_major,
                fractal=512,
                compact=pl.CompactMode.row_plus_one,
            ),
        ] = pl.tile.create(
            [lane_rows, 2 * PROJECTION_K_TILE],
            pl.BF16,
            target_memory=pl.Mem.Vec,
        )
        packed1: pl.Tile[
            [lane_rows, 2 * PROJECTION_K_TILE],
            pl.BF16,
            pl.MemRef("hc_projection_nz", slots=2)[1],
            pl.Mem.Vec,
            pl.TileView(
                blayout=pl.TileLayout.col_major,
                slayout=pl.TileLayout.row_major,
                fractal=512,
                compact=pl.CompactMode.row_plus_one,
            ),
        ] = pl.tile.create(
            [lane_rows, 2 * PROJECTION_K_TILE],
            pl.BF16,
            target_memory=pl.Mem.Vec,
        )
        for stage in pl.unroll(HC_DIM // PROJECTION_SPLITS // PROJECTION_K_TILE):
            if stage >= 2:
                pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, stage % 2 + 4)
            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, stage % slots)
            raw: pl.Tile[
                [lane_rows, PROJECTION_K_TILE],
                pl.BF16,
                pl.MemRef("hc_projection_raw", slots=slots)[stage % slots],
                pl.Mem.Vec,
            ] = pl.tile.create(
                [lane_rows, PROJECTION_K_TILE],
                pl.BF16,
                target_memory=pl.Mem.Vec,
            )
            valid = pl.set_validshape(raw, active, PROJECTION_K_TILE)
            padded = pl.tile.fillpad_inplace(valid, pad_value=pl.PadValue.zero)
            full_source = pl.set_validshape(padded, lane_rows, PROJECTION_K_TILE)
            flat = pl.reshape(full_source, [lane_rows * PROJECTION_K_TILE])
            if stage % 2 == 0:
                _hc_pre_projection_convert(flat, packed0, sums, lane_rows)
            else:
                _hc_pre_projection_convert(flat, packed1, sums, lane_rows)
            pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, stage % 2 + 4)
            if stage + slots < (HC_DIM // PROJECTION_SPLITS // PROJECTION_K_TILE):
                pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, stage % slots)
                pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, stage % slots)
                next_raw: pl.Tile[
                    [lane_rows, PROJECTION_K_TILE],
                    pl.BF16,
                    pl.MemRef("hc_projection_raw", slots=slots)[stage % slots],
                    pl.Mem.Vec,
                ] = pl.load(
                    flat_x,
                    [row, k + (stage + slots) * PROJECTION_K_TILE],
                    [lane_rows, PROJECTION_K_TILE],
                    valid_shape=[active, PROJECTION_K_TILE],
                    target_memory=pl.Mem.Vec,
                )
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, stage % slots)
            pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, stage % 2 + 4)
            pl.system.wait_intra_block(pl.cast(stage % slots, pl.INT32), pipe=pl.PipeType.MTE3)
            dest: pl.Tile[
                [2 * lane_rows, 2 * PROJECTION_K_TILE],
                pl.BF16,
                pl.MemRef("hc_projection_l1", slots=slots)[stage % slots],
                pl.Mem.Mat,
            ] = pl.tile.create(
                [2 * lane_rows, 2 * PROJECTION_K_TILE],
                pl.BF16,
                target_memory=pl.Mem.Mat,
            )
            if stage % 2 == 0:
                _sent0 = pl.tile.assemble(dest, packed0, [lane * lane_rows, 0])
            else:
                _sent1 = pl.tile.assemble(dest, packed1, [lane * lane_rows, 0])
            pl.system.set_intra_block(pl.cast(stage % slots + slots, pl.INT32), pipe=pl.PipeType.MTE3)
            if stage + 2 < (HC_DIM // PROJECTION_SPLITS // PROJECTION_K_TILE):
                pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, stage % 2 + 4)
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 7)
        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 7)
        pl.store(row_square, [split, real_row], squares)
        pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 7)
        pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 7)
        # Drain PIPE_MTE3 stores to GM before kernel exit and before reusing the raw ring.
        pl.system.barrier(pipe=pl.PipeType.ALL, core_type=pl.KernelType.AIV)
    return squares


@pl.jit.incore(level=pl.Level.CORE_GROUP)
def _hc_pre_projection(
    x: pl.Tensor,
    weight: pl.Tensor,
    partials: pl.Out[pl.Tensor],
    squares: pl.Out[pl.Tensor],
    row_blocks: pl.Scalar[pl.INDEX],
    row_tile: pl.constexpr,
    slots: pl.constexpr,
):
    partials = _hc_pre_projection_aic(weight, partials, row_blocks, row_tile, slots)
    squares = _hc_pre_projection_aiv(x, squares, row_blocks, row_tile // 2, slots)
    return partials, squares


@pl.jit.inline(auto_scope=False)
def _hc_pre_weighted_norm(
    x: pl.Tensor,
    incoming: pl.Tensor,
    weight: pl.Tensor,
    norm: pl.Tensor,
    payload: pl.Tensor,
    scales: pl.Tensor,
    identity_mix: pl.Scalar[pl.BOOL],
):
    rows = pl.tensor.dim(x, 0)
    norm_row_tile = 4
    if rows <= 64:
        norm_row_tile = 2
    norm_blocks = (rows + norm_row_tile - 1) // norm_row_tile
    norm_workers = pl.min(norm_blocks, pl.system.available_aiv_count())
    with pl.spmd(norm_workers, name_hint="hc_pre_apply_norm_quant"):
        norm, payload, scales = _hc_pre_apply_norm_quant(
            x, incoming, weight, norm, payload, scales, norm_row_tile, identity_mix
        )


@pl.jit.inline(auto_scope=False)
def _hc_pre_reduce(
    partials: pl.Tensor,
    squares: pl.Tensor,
    scale: pl.Tensor,
    base: pl.Tensor,
    pre: pl.Tensor,
    post: pl.Tensor,
    mix: pl.Tensor,
):
    # Limit output stores to the live rows, independently of the split-K scratch pitch.
    rows = pl.tensor.dim(pre, 0)
    reduce_workers = pl.min((rows + 3) // 4, pl.system.available_aiv_count())
    with pl.spmd(reduce_workers, name_hint="hc_pre_reduce_mix"):
        pre, post, mix = _hc_pre_reduce_mix(partials, squares, scale, base, pre, post, mix, rows)


@pl.jit.inline(auto_scope=False)
def prefill_hc_pre(
    x: pl.Tensor,
    incoming: pl.Tensor,
    function: pl.Tensor,
    scale: pl.Tensor,
    base: pl.Tensor,
    weight: pl.Tensor,
    pre: pl.Tensor,
    post: pl.Tensor,
    mix: pl.Tensor,
    norm: pl.Tensor,
    payload: pl.Tensor,
    scales: pl.Tensor,
    projection_row_tile: pl.constexpr,
    identity_mix: pl.Scalar[pl.BOOL],
):
    """Produce HC mixes and QKV activations. Identity mix selects residual stream zero."""
    rows = pl.tensor.dim(x, 0)
    _hc_pre_weighted_norm(x, incoming, weight, norm, payload, scales, identity_mix)
    blocks = (rows + projection_row_tile - 1) // projection_row_tile
    workers = pl.min(blocks * PROJECTION_SPLITS, pl.system.available_cluster_count())
    workers = pl.min(workers, pl.system.available_aiv_count() // 2)
    pitch = blocks * projection_row_tile
    partials = pl.create_tensor([PROJECTION_SPLITS, pitch, MIX_HC], dtype=pl.FP32)
    squares = pl.create_tensor([PROJECTION_SPLITS, pitch], dtype=pl.FP32)
    with pl.spmd(workers, name_hint="hc_pre_projection"):
        partials, squares = _hc_pre_projection(
            x,
            function,
            partials,
            squares,
            blocks,
            projection_row_tile,
            4 - projection_row_tile // 128,
        )
    _hc_pre_reduce(partials, squares, scale, base, pre, post, mix)
    return norm, payload, scales


@pl.jit.inline(auto_scope=False)
def _unpack_row(
    packed: pl.Tensor,
    src: pl.Scalar[pl.INDEX],
    kv: pl.Tensor,
    dst: pl.Scalar[pl.INDEX],
    fp4: pl.constexpr,
):
    """Decode a 320-byte or 544-byte record with its inline BF16 multipliers."""
    if fp4:
        raw = pl.load(packed, [src, 0], [1, COMPRESSED_CACHE_BYTES], target_memory=pl.Mem.Vec)
        values = pl.reinterpret_view(raw, pl.FP4E2M1X2)
        words = pl.reinterpret_view(raw, pl.UINT16, shape=[COMPRESSED_CACHE_BYTES // 2])
    else:
        raw = pl.load(packed, [src, 0], [1, WINDOW_CACHE_BYTES], target_memory=pl.Mem.Vec)
        values = pl.reinterpret_view(pl.reinterpret_view(raw, pl.INT8), pl.FP8E4M3FN)
        words = pl.reinterpret_view(raw, pl.UINT16, shape=[WINDOW_CACHE_BYTES // 2])
    result = pl.tile.create([HEAD_DIM], dtype=pl.BF16, target_memory=pl.Mem.Vec)
    with pl.reg_scope():
        mask = pl.reg.full_mask(lanes=128)
        lane = pl.reg.index_gen(0, lanes=128, dtype=pl.UINT16)
        if fp4:
            factors = pl.reg.load(words, COMPRESSED_CACHE_BYTES // 2 - 128, lanes=128)
            groups = pl.reg.shift_rights(lane, 4, mask)
        else:
            factors = pl.reg.load(words, WINDOW_CACHE_BYTES // 2 - 128, lanes=128)
            groups = pl.reg.shift_rights(lane, 5, mask)
        for frag in pl.unroll(4):
            if fp4:
                data = pl.reg.load(values, frag * 64, lanes=64)
                value = pl.reg.convert(data, dtype=pl.BF16)
                index = pl.reg.adds(groups, pl.cast(96 + frag * 8, pl.UINT16), mask)
            else:
                data = pl.reg.load(values, frag * 128, lanes=128)
                expanded = pl.reg.convert(data, dtype=pl.FP32)
                value = pl.reg.convert(expanded, dtype=pl.BF16, rounding="R", saturate=False)
                index = pl.reg.adds(groups, pl.cast(112 + frag * 4, pl.UINT16), mask)
            scale = pl.reg.interpret_cast(pl.reg.gather_lanes(factors, index), dtype=pl.BF16)
            _stored = pl.reg.store(result, frag * 128, pl.reg.mul(value, scale, mask), mask)
    pl.store(pl.reshape(result, [1, HEAD_DIM]), [dst, 0], kv)


@pl.jit.inline(auto_scope=False)
def _load_paged(
    cache: pl.Tensor,
    slots: pl.Tensor,
    count: pl.Scalar[pl.INDEX],
    kv: pl.Tensor,
    offset: pl.Scalar[pl.INDEX],
    fp4: pl.constexpr,
):
    rows = pl.tensor.dim(cache, 0) * pl.tensor.dim(cache, 1)
    packed = pl.reshape(cache, [rows, pl.tensor.dim(cache, 3)])
    workers = pl.max(1, pl.min(count, pl.system.available_aiv_count()))
    with pl.spmd(workers, name_hint="prefill_load_paged") as ready:
        for row in pl.range(pl.tile.get_block_idx(), count, workers):
            slot = pl.read(slots, [row])
            if slot >= 0:
                _unpack_row(packed, pl.cast(slot, pl.INDEX), kv, offset + row, fp4)
            else:
                kv[offset + row : offset + row + 1, :] = pl.full([1, HEAD_DIM], dtype=pl.BF16, value=0.0)
    return ready


@pl.jit.inline(auto_scope=False)
def prepare_prefill_main_lowlat(
    compressed: pl.Tensor,
    slots: pl.Tensor,
    count: pl.Scalar[pl.INDEX],
    kv: pl.Tensor,
    main_offset: pl.Scalar[pl.INDEX],
):
    """Stage gathered C1A or C2A keys after the sliding-window workspace."""
    return _load_paged(compressed, slots, count, kv, main_offset, True)


@pl.jit.inline(auto_scope=False)
def prefill_window_kv_lowlat(
    projected: pl.Tensor,
    active: pl.Scalar[pl.INT32],
    capacity: pl.Scalar[pl.INDEX],
    wkv_norm: pl.Tensor,
    local_rope_cos: pl.Tensor,
    local_rope_sin: pl.Tensor,
    kv_write_slots: pl.Tensor,
    kv_active: pl.Scalar[pl.INT32],
    history_slots: pl.Tensor,
    window_cache: pl.Tensor,
    kv_work: pl.Tensor,
    cp_window: pld.DistributedTensor,
    cp_arrived: pld.DistributedTensor,
    restore: pl.Tensor,
    group_base: pl.Scalar[pl.INT32],
    cp_rank: pl.Scalar[pl.INT32],
    epoch: pl.Scalar[pl.INT32],
    rope_positions: pl.Tensor,
    after: pl.Scalar[pl.TASK_ID],
):
    """Snapshot history, gather packed local rows and publish only final SWA writers."""
    history = pl.tensor.dim(history_slots, 0)
    snapshot = _load_paged(window_cache, history_slots, history, kv_work, 0, False)
    local = pl.create_tensor([capacity, WINDOW_CACHE_BYTES], dtype=pl.UINT8)
    workers = pl.max(1, pl.min((capacity + 7) // 8, pl.system.available_aiv_count()))
    with pl.spmd(workers, name_hint="prefill_pack_window"):
        weight = pl.load(wkv_norm, [0], [HEAD_DIM], target_memory=pl.Mem.Vec)
        for row in pl.range(pl.tile.get_block_idx() * 8, capacity, workers * 8):
            live = pl.max(0, pl.min(8, active - row))
            if live > 0:
                keys = pl.load(
                    projected,
                    [row, Q_LORA],
                    [8, HEAD_DIM],
                    valid_shape=[live, HEAD_DIM],
                    target_memory=pl.Mem.Vec,
                )
                raw = pl.reshape(pl.set_validshape(keys, 8, HEAD_DIM), [8 * HEAD_DIM])
                cos = pl.tile.create([8, 32], dtype=pl.FP32, target_memory=pl.Mem.Vec)
                sin = pl.tile.create([8, 32], dtype=pl.FP32, target_memory=pl.Mem.Vec)
                for i in pl.range(live):
                    pos = pl.read(rope_positions, [row + i])
                    cos = pl.tile.gather_row(cos, local_rope_cos, [i, 0], [pos, 0], [1, 32])
                    sin = pl.tile.gather_row(sin, local_rope_sin, [i, 0], [pos, 0], [1, 32])
                data, scales = _window_postprocess(
                    raw, weight, pl.reshape(cos, [256]), pl.reshape(sin, [256]), live
                )
                factors = pl.reinterpret_view(scales, pl.UINT8, shape=[8, 32])
                pl.store(pl.set_validshape(pl.reshape(data, [8, HEAD_DIM]), live, HEAD_DIM), [row, 0], local)
                pl.store(pl.set_validshape(factors, live, 32), [row, HEAD_DIM], local)
            if live < 8 and row + live < capacity:
                zero = pl.tile.full([8, WINDOW_CACHE_BYTES], dtype=pl.UINT8, value=0)
                padding = pl.min(8, capacity - row) - live
                pl.store(pl.set_validshape(zero, padding, WINDOW_CACHE_BYTES), [row + live, 0], local)
    total = capacity * TP_SIZE
    storage = pl.create_tensor([total, WINDOW_CACHE_BYTES], dtype=pl.UINT8)
    packed, gathered = _gather_rows_after(
        local,
        cp_window,
        cp_arrived,
        storage,
        group_base,
        cp_rank,
        total,
        epoch,
        TP_SIZE,
        WINDOW_CACHE_BYTES,
        after,
    )
    flat = pl.reshape(window_cache, [pl.tensor.dim(window_cache, 0) * BLOCK_SIZE, WINDOW_CACHE_BYTES])
    writers = pl.max(1, pl.min(kv_active, pl.system.available_aiv_count()))
    with pl.spmd(writers, name_hint="prefill_restore_window", deps=[snapshot, gathered]) as _restored:
        for row in pl.range(pl.tile.get_block_idx(), kv_active, writers):
            source = pl.cast(pl.read(restore, [row]), pl.INDEX)
            if source >= 0:
                _unpack_row(packed, source, kv_work, history + row, False)
                slot = pl.read(kv_write_slots, [row])
                if slot >= 0:
                    record = pl.load(packed, [source, 0], [1, WINDOW_CACHE_BYTES])
                    pl.store(record, [slot, 0], flat)
            else:
                kv_work[history + row : history + row + 1, :] = pl.full(
                    [1, HEAD_DIM], dtype=pl.BF16, value=0.0
                )
    return gathered


@pl.jit.inline(auto_scope=False)
def _gather_compressed(
    latent: pl.Tensor,
    packed: pl.Tensor,
    positions: pl.Tensor,
    wk: pl.Tensor,
    index_norm: pl.Tensor,
    cos: pl.Tensor,
    sin: pl.Tensor,
    slots: pl.Tensor,
    cache: pl.Tensor,
    index: pl.Tensor,
    scales: pl.Tensor,
    window: pld.DistributedTensor,
    arrived: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32],
    epoch: pl.Scalar[pl.INT32],
    count: pl.Scalar[pl.INT32],
    ratio: pl.constexpr,
):
    """Coalesce a compressed row, its index key and four UE8M0 codes into a single exchange."""
    rows = pl.tensor.dim(latent, 0)
    active = pl.cast(rows, pl.INT32)
    projection = pl.create_tensor([rows, 128], dtype=pl.BF16)
    local_latent = pl.reshape(latent, [rows, HEAD_DIM])
    index_projection(local_latent, wk, projection, active)
    identity = pl.create_tensor([1, rows], dtype=pl.INT32)
    workers = pl.max(1, pl.min((rows + 63) // 64, pl.system.available_aiv_count()))
    with pl.spmd(workers, name_hint="prefill_local_index_slots"):
        for start in pl.range(pl.tile.get_block_idx() * 64, rows, workers * 64):
            ids = pl.add(pl.arange(0, [1, 64], dtype=pl.INT32), pl.cast(start, pl.INT32))
            identity[0:1, start : start + 64] = pl.set_validshape(ids, 1, pl.min(64, rows - start))
    keys = pl.create_tensor([rows, 64], dtype=pl.UINT8)
    codes = pl.create_tensor([rows, 4], dtype=pl.UINT8)
    writers = pl.max(1, pl.min(rows, pl.system.available_aiv_count()))
    with pl.spmd(writers, name_hint="prefill_local_index_pack") as ready:
        publish_index_rows(projection, index_norm, cos, sin, identity, positions, codes, keys, active, 64, 0)
    records = pl.create_tensor([rows, COMPRESSED_RECORD_BYTES], dtype=pl.UINT8)
    with pl.spmd(writers, name_hint="prefill_coalesce_kv", deps=[ready]) as coalesced:
        for row in pl.range(pl.tile.get_block_idx() * 16, rows, writers * 16):
            live = pl.min(16, rows - row)
            data = pl.load(packed, [row, 0], [16, 320], valid_shape=[live, 320])
            key = pl.load(keys, [row, 0], [16, 64], valid_shape=[live, 64])
            sf = pl.load(codes, [row, 0], [16, 32], valid_shape=[live, 4])
            sf_pad = pl.fillpad(sf, pad_value=pl.PadValue.zero)
            pl.store(data, [row, 0], records)
            pl.store(key, [row, 320], records)
            pl.store(pl.set_validshape(sf_pad, live, 32), [row, 384], records)
    storage = pl.create_tensor([TP_SIZE * rows, COMPRESSED_RECORD_BYTES], dtype=pl.UINT8)
    gathered, complete = _gather_rows_after(
        records,
        window,
        arrived,
        storage,
        0,
        rank,
        rows * TP_SIZE,
        epoch,
        TP_SIZE,
        COMPRESSED_RECORD_BYTES,
        coalesced,
    )
    cache_rows = pl.tensor.dim(cache, 0) * pl.tensor.dim(cache, 1)
    flat = pl.reshape(cache, [cache_rows, COMPRESSED_CACHE_BYTES])
    index_rows = pl.tensor.dim(index, 0) * pl.tensor.dim(index, 1)
    key_pool = pl.reshape(index, [index_rows, 64])
    sf_pool = pl.reshape(scales, [index_rows, 4])
    width = (count + 2 * TP_SIZE - 1) // (2 * TP_SIZE)
    with pl.spmd(writers, name_hint="prefill_publish_compressed", deps=[complete]) as published:
        for token in pl.range(pl.tile.get_block_idx(), count, writers):
            slot = pl.read(slots, [token])
            if slot >= 0:
                segment = token // width
                owner = pl.min(segment, 2 * TP_SIZE - 1 - segment)
                source = owner * rows + token % width // ratio
                if segment >= TP_SIZE:
                    if ratio == 2:
                        source = source + rows // 2
                    else:
                        source = source + width
                value = pl.load(gathered, [source, 0], [1, COMPRESSED_CACHE_BYTES])
                key_row = pl.load(gathered, [source, 320], [1, 64])
                sf_row = pl.load(gathered, [source, 384], [1, 32])
                factor = pl.reinterpret_view(sf_row, pl.FP8E8M0)
                pl.store(value, [slot, 0], flat)
                pl.store(key_row, [slot, 0], key_pool)
                pl.store(pl.set_validshape(factor, 1, 4), [slot, 0], sf_pool)
    return published


@pl.jit.inline(auto_scope=False)
def prefill_c1a_compressor_lowlat(
    hidden: pl.Tensor,
    wkv: pl.Tensor,
    gamma: pl.Tensor,
    positions: pl.Tensor,
    cos: pl.Tensor,
    sin: pl.Tensor,
    wk: pl.Tensor,
    index_norm: pl.Tensor,
    slots: pl.Tensor,
    cache: pl.Tensor,
    index: pl.Tensor,
    scales: pl.Tensor,
    window: pld.DistributedTensor,
    arrived: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32],
    epoch: pl.Scalar[pl.INT32],
    local_count: pl.Scalar[pl.INT32],
    count: pl.Scalar[pl.INT32],
):
    """Project local C1A rows using local absolute positions and global final-writer slots."""
    rows = pl.tensor.dim(hidden, 0)
    projected = pl.create_tensor([rows, HEAD_DIM], dtype=pl.BF16)
    c1a_compressor_project(hidden, wkv, projected, local_count, 32, 64, pl.CachePolicy.DEFAULT)
    latent = pl.create_tensor([rows, HEAD_DIM], dtype=pl.BF16)
    packed = pl.create_tensor([rows, COMPRESSED_CACHE_BYTES], dtype=pl.UINT8)
    workers = pl.max(1, pl.min((rows + 7) // 8, pl.system.available_aiv_count()))
    with pl.spmd(workers, name_hint="prefill_c1a_pack"):
        gain = pl.load(gamma, [0], [HEAD_DIM], target_memory=pl.Mem.Vec)
        for start in pl.range(pl.tile.get_block_idx() * 8, rows, workers * 8):
            live = pl.max(0, pl.min(8, local_count - start))
            if live > 0:
                x = pl.load(
                    projected,
                    [start, 0],
                    [8, HEAD_DIM],
                    valid_shape=[live, HEAD_DIM],
                    target_memory=pl.Mem.Vec,
                )
                values = pl.reshape(pl.set_validshape(x, 8, HEAD_DIM), [4096])
                c = pl.tile.create([8, 64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
                s = pl.tile.create([8, 64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
                for i in pl.range(live):
                    pos = pl.read(positions, [start + i])
                    c = pl.tile.gather_row(c, cos, [i, 0], [pos, 0], [1, 32])
                    s = pl.tile.gather_row(s, sin, [i, 0], [pos, 0], [1, 32])
                # Keep automatic pipe synchronization across the in-place vector calls and stores.
                norm = _c1a_publish_normalize(values, gain, live)
                pl.store(
                    pl.set_validshape(pl.reshape(norm, [8, HEAD_DIM]), live, HEAD_DIM), [start, 0], latent
                )
                rotated = _c1a_publish_rotate(norm, pl.reshape(c, [512]), pl.reshape(s, [512]), live)
                data, factors = _c1a_publish_quantize(rotated, live)
                pl.store(pl.set_validshape(pl.reshape(data, [8, 512]), live, 256), [start, 0], packed)
                scale_bytes = pl.reinterpret_view(factors, pl.UINT8, shape=[8, 128])
                pl.store(pl.set_validshape(scale_bytes, live, 64), [start, 256], packed)
            if start + live < rows and live < 8:
                padding = pl.min(8, rows - start) - live
                zeros = pl.tile.full([8, HEAD_DIM], dtype=pl.BF16, value=0.0)
                empty = pl.tile.full([8, COMPRESSED_CACHE_BYTES], dtype=pl.UINT8, value=0)
                pl.store(pl.set_validshape(zeros, padding, HEAD_DIM), [start + live, 0], latent)
                pl.store(pl.set_validshape(empty, padding, COMPRESSED_CACHE_BYTES), [start + live, 0], packed)
    local_positions = pl.reshape(positions, [rows])
    return _gather_compressed(
        latent,
        packed,
        local_positions,
        wk,
        index_norm,
        cos,
        sin,
        slots,
        cache,
        index,
        scales,
        window,
        arrived,
        rank,
        epoch,
        count,
        1,
    )


@pl.jit.inline(auto_scope=False)
def _c2a_tail_row(row: pl.Scalar[pl.INDEX], width: pl.Scalar[pl.INDEX], count: pl.Scalar[pl.INDEX]):
    segment = row // width
    owner = pl.min(segment, 2 * TP_SIZE - 1 - segment)
    tail_side = segment // TP_SIZE
    end = pl.min(count, (segment + 1) * width)
    return (owner * 2 + tail_side + 1) * STATE_CAPACITY - (end - row)


@pl.jit.inline(auto_scope=False)
def prefill_c2a_compressor_lowlat(
    hidden: pl.Tensor,
    wkv: pl.Tensor,
    wgate: pl.Tensor,
    gamma: pl.Tensor,
    positions: pl.Tensor,
    state_table: pl.Tensor,
    state: pl.Tensor,
    cos: pl.Tensor,
    sin: pl.Tensor,
    wk: pl.Tensor,
    index_norm: pl.Tensor,
    slots: pl.Tensor,
    cache: pl.Tensor,
    index: pl.Tensor,
    scales: pl.Tensor,
    tail_window: pld.DistributedTensor,
    tail_arrived: pld.DistributedTensor,
    window: pld.DistributedTensor,
    arrived: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32],
    epoch: pl.Scalar[pl.INT32],
    local_count: pl.Scalar[pl.INT32],
    count: pl.Scalar[pl.INT32],
):
    """Pool on the odd token owner using global absolute positions and the replicated eight-row ring."""
    local_rows = pl.tensor.dim(hidden, 0)
    width = pl.cast((count + 2 * TP_SIZE - 1) // (2 * TP_SIZE), pl.INDEX)
    half = (local_rows + 3) // 4
    head = pl.max(0, pl.min(width, count - rank * width))
    tail_count = local_count - head
    values = pl.create_tensor([local_rows, HEAD_DIM], dtype=pl.FP32)
    scores = pl.create_tensor([local_rows, HEAD_DIM], dtype=pl.FP32)
    c1a_compressor_project(hidden, wkv, values, local_count, 32, 64, pl.CachePolicy.DEFAULT)
    c1a_compressor_project(hidden, wgate, scores, local_count, 32, 64, pl.CachePolicy.DEFAULT)
    local_tails = pl.create_tensor([2 * STATE_CAPACITY, 4 * HEAD_DIM], dtype=pl.BF16)
    with pl.spmd(
        pl.min(2 * STATE_CAPACITY, pl.system.available_aiv_count()), name_hint="c2a_pack_cp_tails"
    ) as tails_packed:
        worker = pl.tile.get_block_idx()
        for slot in pl.range(worker, 2 * STATE_CAPACITY, pl.tile.get_block_num()):
            row = head - STATE_CAPACITY + slot
            valid = row >= 0
            if slot >= STATE_CAPACITY:
                row = head + tail_count - 2 * STATE_CAPACITY + slot
                valid = row >= head
            if valid:
                v = pl.load(values, [row, 0], [1, HEAD_DIM])
                s = pl.load(scores, [row, 0], [1, HEAD_DIM])
                pl.store(pl.reinterpret_view(v, pl.BF16), [slot, 0], local_tails)
                pl.store(pl.reinterpret_view(s, pl.BF16), [slot, 2 * HEAD_DIM], local_tails)
            else:
                local_tails[slot : slot + 1, :] = pl.full([1, 4 * HEAD_DIM], dtype=pl.BF16, value=0.0)
    tail_storage = pl.create_tensor([TP_SIZE * 2 * STATE_CAPACITY, 4 * HEAD_DIM], dtype=pl.BF16)
    tails, tails_ready = _gather_rows_after(
        local_tails,
        tail_window,
        tail_arrived,
        tail_storage,
        0,
        rank,
        TP_SIZE * 2 * STATE_CAPACITY,
        epoch,
        TP_SIZE,
        4 * HEAD_DIM,
        tails_packed,
    )
    local = pl.create_tensor([2 * half, HEAD_DIM], dtype=pl.BF16)
    packed = pl.create_tensor([2 * half, COMPRESSED_CACHE_BYTES], dtype=pl.UINT8)
    pair_positions = pl.create_tensor([2 * half], dtype=pl.INT32)
    position_view = pl.reshape(pair_positions, [1, 2 * half])
    sr = pl.reshape(state, [pl.tensor.dim(state, 0) * STATE_CAPACITY, 2 * HEAD_DIM])
    workers = pl.max(1, pl.min(2 * half, pl.system.available_aiv_count()))
    with pl.spmd(workers, name_hint="c2a_cp_local_pool", deps=[tails_ready]) as pooled:
        block = pl.read(state_table, [0, 0])
        worker = pl.tile.get_block_idx()
        weight = pl.reshape(pl.load(gamma, [0], [HEAD_DIM], target_memory=pl.Mem.Vec), [HEAD_DIM])
        for pair in pl.range(worker, 2 * half, workers):
            segment = pl.cast(rank, pl.INDEX)
            local_start = pl.cast(0, pl.INDEX)
            length = head
            if pair >= half:
                segment = 2 * TP_SIZE - 1 - rank
                local_start = head
                length = tail_count
            within = (pair % half) * 2
            local_row = local_start + within
            row = segment * width + within
            rope_row = pl.cast(0, pl.INT32)
            result = pl.tile.full([HEAD_DIM], dtype=pl.BF16, value=0.0)
            if within < length and block >= 0 and block < pl.tensor.dim(state, 0):
                position = pl.cast(pl.read(positions, [row]), pl.INDEX)
                if position % 2 == 0:
                    within = within + 1
                    row = row + 1
                    local_row = local_row + 1
                    position = position + 1
                if within < length and position >= 0:
                    ck = pl.reshape(
                        pl.load(values, [local_row, 0], [1, HEAD_DIM], target_memory=pl.Mem.Vec), [HEAD_DIM]
                    )
                    cs = pl.reshape(
                        pl.load(scores, [local_row, 0], [1, HEAD_DIM], target_memory=pl.Mem.Vec), [HEAD_DIM]
                    )
                    pk = pl.create_tile([1, HEAD_DIM], dtype=pl.FP32, target_memory=pl.Mem.Vec)
                    ps = pl.create_tile([1, HEAD_DIM], dtype=pl.FP32, target_memory=pl.Mem.Vec)
                    if within > 0:
                        pk = pl.load(values, [local_row - 1, 0], [1, HEAD_DIM], target_memory=pl.Mem.Vec)
                        ps = pl.load(scores, [local_row - 1, 0], [1, HEAD_DIM], target_memory=pl.Mem.Vec)
                    elif row > 0:
                        source = _c2a_tail_row(row - 1, width, count)
                        pkw = pl.load(tails, [source, 0], [1, 2 * HEAD_DIM], target_memory=pl.Mem.Vec)
                        psw = pl.load(
                            tails, [source, 2 * HEAD_DIM], [1, 2 * HEAD_DIM], target_memory=pl.Mem.Vec
                        )
                        pk = pl.reinterpret_view(pkw, pl.FP32)
                        ps = pl.reinterpret_view(psw, pl.FP32)
                    else:
                        source = block * STATE_CAPACITY + (position - 1) % STATE_CAPACITY
                        pk = pl.load(sr, [source, 0], [1, HEAD_DIM], target_memory=pl.Mem.Vec)
                        ps = pl.load(sr, [source, HEAD_DIM], [1, HEAD_DIM], target_memory=pl.Mem.Vec)
                    result, rotated = _pool_normalize(
                        ck, cs, pl.reshape(pk, [HEAD_DIM]), pl.reshape(ps, [HEAD_DIM]), weight
                    )
                    rope_row = pl.cast(position - 1, pl.INT32)
                    cosine_tile = pl.load(cos, [rope_row, 0], [1, 32], target_memory=pl.Mem.Vec)
                    sine_tile = pl.load(sin, [rope_row, 0], [1, 32], target_memory=pl.Mem.Vec)
                    data, factors = _rotate_quantize(
                        rotated, pl.reshape(cosine_tile, [32]), pl.reshape(sine_tile, [32])
                    )
                    pl.store(pl.reshape(data, [1, 256]), [pair, 0], packed)
                    scale_bytes = pl.reinterpret_view(factors, pl.UINT8, shape=[1, 128])
                    pl.store(pl.set_validshape(scale_bytes, 1, 64), [pair, 256], packed)
                else:
                    packed[pair : pair + 1, :] = pl.full([1, COMPRESSED_CACHE_BYTES], dtype=pl.UINT8, value=0)
            else:
                packed[pair : pair + 1, :] = pl.full([1, COMPRESSED_CACHE_BYTES], dtype=pl.UINT8, value=0)
            pl.store(pl.reshape(result, [1, HEAD_DIM]), [pair, 0], local)
            pos_tile = pl.tile.create([8], dtype=pl.INT32, target_memory=pl.Mem.Vec)
            pl.tile.write(pos_tile, [0], rope_row)
            pl.store(pl.set_validshape(pl.reshape(pos_tile, [1, 8]), 1, 1), [0, pair], position_view)
    published = _gather_compressed(
        local,
        packed,
        pair_positions,
        wk,
        index_norm,
        cos,
        sin,
        slots,
        cache,
        index,
        scales,
        window,
        arrived,
        rank,
        epoch,
        count,
        2,
    )
    tail_rows = pl.min(count, STATE_CAPACITY)
    tail_workers = pl.max(1, pl.min(tail_rows, pl.system.available_aiv_count()))
    with pl.spmd(tail_workers, name_hint="c2a_cp_commit_tail", deps=[pooled, published]) as committed:
        block = pl.read(state_table, [0, 0])
        worker = pl.tile.get_block_idx()
        for offset in pl.range(worker, tail_rows, pl.tile.get_block_num()):
            row = count - 1 - offset
            position = pl.cast(pl.read(positions, [row]), pl.INDEX)
            if position >= 0 and block >= 0 and block < pl.tensor.dim(state, 0):
                source = _c2a_tail_row(row, width, count)
                words = pl.load(tails, [source, 0], [1, 4 * HEAD_DIM])
                pl.store(
                    pl.reinterpret_view(words, pl.FP32),
                    [block * STATE_CAPACITY + position % STATE_CAPACITY, 0],
                    sr,
                )
    complete = pl.system.task_dummy(deps=[committed, published])
    return complete


def prefill_batch_layout(args):
    """Resolve the single request served by this TP group."""
    capacity = args.tokens
    if getattr(args, "requests", 1) != 1 or getattr(args, "dp", 1) not in (1, None):
        raise ValueError("Pure TP prefill serves a single request")
    if not 0 < capacity <= PREFILL_MAX_TOKENS:
        raise ValueError(f"Expected chunk capacity between 1 and {PREFILL_MAX_TOKENS}")

    def single(value, default):
        if value is None:
            return default
        while isinstance(value, (list, tuple)):
            if len(value) != 1:
                raise ValueError("Pure TP prefill serves one request per group")
            value = value[0]
        return int(value)

    count = single(getattr(args, "dp_tokens", None), None)
    length = single(getattr(args, "query_lens", None), capacity if count is None else count)
    if count is not None and count != length:
        raise ValueError("Token count and scheduled query length differ")
    prefix = 127 if getattr(args, "case", "normal") == "prefix" else 0
    start = single(getattr(args, "start_pos", None), prefix)
    if not 0 <= length <= capacity or start < 0 or start + length > M.max_position_embeddings:
        raise ValueError("Chunk exceeds prefill capacity or position range")
    return [[length]], [[start]]


def prefill_window_pages(lengths, starts):
    """Size a rolling target and draft window for the next verification step."""
    if len(lengths) != 1 or len(starts) != 1:
        raise ValueError("Expected one prompt length and start")
    limit = starts[0] + lengths[0] + DECODE_SEQ
    return _window_pages((limit + BLOCK_SIZE - 1) // BLOCK_SIZE)


def _window_pages(prefix_pages):
    retained = (M.sliding_window + DECODE_SEQ + BLOCK_SIZE - 2) // BLOCK_SIZE + 1
    return max(MIN_WINDOW_TABLE_PAGES, min(prefix_pages, retained))


def paged_slots(
    positions: torch.Tensor,
    request_ids: torch.Tensor,
    block_table: torch.Tensor,
    storage_block_size: int = BLOCK_SIZE,
    logical_divisor: int = 1,
    publish_only_complete: bool = False,
    *,
    rolling: bool = False,
) -> torch.Tensor:
    """Map logical token positions to flattened physical cache rows."""
    if positions.ndim != 1 or request_ids.shape != positions.shape or block_table.ndim != 2:
        raise ValueError("positions/request_ids must be matching vectors and block_table must be a matrix")
    if storage_block_size <= 0 or logical_divisor <= 0:
        raise ValueError("storage_block_size and logical_divisor must be positive")
    if any(value.dtype not in (torch.int32, torch.int64) for value in (positions, request_ids, block_table)):
        raise ValueError("positions, request_ids and block_table must contain integer indices")
    publish = torch.ones_like(positions, dtype=torch.bool)
    if publish_only_complete and logical_divisor > 1:
        publish = (positions + 1).remainder(logical_divisor) == 0
    slots = torch.full_like(positions, -1, dtype=torch.int64)
    logical = torch.div(positions[publish], logical_divisor, rounding_mode="floor")
    logical_block = torch.div(logical, storage_block_size, rounding_mode="floor")
    if rolling:
        logical_block = logical_block.remainder(block_table.shape[1])
    offset = logical.remainder(storage_block_size)
    active_requests = request_ids[publish]
    if bool(((active_requests < 0) | (active_requests >= block_table.shape[0])).any()):
        raise ValueError("published request id is outside the block table")
    if bool(((logical_block < 0) | (logical_block >= block_table.shape[1])).any()):
        raise ValueError("block table does not cover a required logical page")
    physical = block_table[request_ids[publish].to(torch.long), logical_block.to(torch.long)]
    if bool((physical < 0).any()):
        raise ValueError("required logical page has no physical allocation")
    slots[publish] = physical.to(torch.int64) * storage_block_size + offset.to(torch.int64)
    return slots


def window_metadata(
    positions: torch.Tensor,
    request_ids: torch.Tensor,
    block_table: torch.Tensor,
    window: int = M.sliding_window,
    *,
    rolling: bool = False,
    swa_valid_starts: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return write slots, chronological SWA lanes (-1 if masked), and live key counts."""
    slots = paged_slots(positions, request_ids, block_table, rolling=rolling)
    lens = torch.minimum(positions + 1, torch.full_like(positions, window)).to(torch.int32)
    offsets = torch.arange(window, device=positions.device)
    starts = positions - lens.to(positions.dtype) + 1
    visible = starts.unsqueeze(-1) + offsets
    valid = offsets.unsqueeze(0) < lens.unsqueeze(-1)
    if swa_valid_starts is not None:
        # A zero-state replay can start at a positive position with no readable SWA prefix.
        # Keep its lane positions, but never look up the stale (possibly unallocated) pages.
        lower = swa_valid_starts[request_ids.long()]
        valid &= visible >= lower.unsqueeze(-1)
        lens = valid.sum(dim=1, dtype=torch.int32)
    indices = torch.full_like(visible, -1, dtype=torch.int64)
    visible_requests = request_ids.unsqueeze(-1).expand_as(visible)
    indices[valid] = paged_slots(visible[valid], visible_requests[valid], block_table, rolling=rolling)
    return slots, indices.to(torch.int32), lens


def make_prefill_plan(
    window_indices,
    query_lens,
    starts,
    history_capacity,
    block_table=None,
    ratio=0,
    main_capacity=1,
    pool_rows=1,
):
    """Translate request-order metadata, never infer a logical position from a reused ring slot."""

    if ratio and (block_table is None or len(block_table) < len(query_lens)):
        raise ValueError("Missing compressed cache block table")
    if len(query_lens) != len(starts) or ratio not in (0, 1, 2):
        raise ValueError("expected matching requests and a V4.1 cache compression ratio")
    history = torch.full((history_capacity,), -1, dtype=torch.int32)
    main = torch.full((main_capacity,), -1, dtype=torch.int32)
    indices = torch.full_like(window_indices, -1)
    row = h = c = 0
    for req, (n, start) in enumerate(zip(query_lens, starts)):
        if n < 0 or start < 0 or row + n > len(indices):
            raise ValueError("invalid packed prefill request")
        if n == 0:
            continue
        retained = min(start, 127)
        if h + retained > len(history):
            raise ValueError("history workspace is too small")
        first_history = window_indices[row, :retained]
        history[h : h + retained] = first_history
        t = torch.arange(n)[:, None]
        width = (start + t + 1).clamp(max=128)
        lane = torch.arange(128)
        relative = t - width + 1 + lane
        logical = torch.where(relative < 0, h + retained + relative, history_capacity + row + relative)
        live = (lane < width) & (window_indices[row : row + n] >= 0)
        if retained and (first_history < 0).any():
            # Historical keys cannot enter the causal window after the first query.
            # An absent source is a zero-filled, masked slot, never a live key for a later row.
            referenced = relative[live & (relative < 0)] + retained
            if (first_history[referenced] < 0).any():
                raise ValueError("a later query references a historical SWA row with no physical slot")
        indices[row : row + n] = torch.where(live, logical, -1).int()
        if ratio:
            page = 128 // ratio
            logical_main = torch.arange((start + n) // ratio)
            if len(logical_main) > block_table.shape[1] * page:
                raise ValueError("Compressed block table is too short")
            ids = block_table[req, logical_main // page].long()
            physical = ids * page + logical_main % page
            count = len(physical)
            if (ids < 0).any() or (physical >= pool_rows).any() or c + count > main_capacity:
                raise ValueError("compressed cache plan exceeds its page table or workspace")
            main[c : c + count] = physical.int()
            c += count
        row += n
        h += retained
    return indices, history, main


def prefill_index_metadata(query_lens, starts, ratio, capacity):
    """Return gathered key starts, exclusive ends and visible lengths in packed query order."""

    ks, ke, klen = torch.zeros((3, capacity), dtype=torch.int32)
    row = base = 0
    for count, prefix in zip(query_lens, starts, strict=True):
        if not count:
            continue
        rows = slice(row, row + count)
        ks[rows] = base
        klen[rows] = (torch.arange(1, count + 1, dtype=torch.int32) + prefix) // ratio
        ke[rows] = base + klen[rows]
        base += (prefix + count) // ratio
        row += count
    return ks, ke, klen


def prefill_store_tail(slots, query_lens, window=128):
    """Keep the latest scheduled writer for each retained physical slot."""
    if window <= 0 or any(n < 0 for n in query_lens) or sum(query_lens) > len(slots):
        raise ValueError("Invalid scheduled lengths for the window slot vector")
    result = slots.clone()
    begin = 0
    for n in query_lens:
        result[begin : begin + max(0, n - window)] = -1
        begin += n
    result[begin:] = -1
    live = torch.where(result >= 0)[0]
    _, inverse = torch.unique(result[live], return_inverse=True)
    last = torch.full_like(live, -1)
    last.scatter_reduce_(0, inverse, live, reduce="amax")
    result[live[live != last[inverse]]] = -1
    return result


def prefill_head_tail_rows(query_lengths, cp_size):
    """Return original packed row IDs per PCP rank using request-local DualChunkSwap."""
    if cp_size < 1 or any(length < 0 for length in query_lengths):
        raise ValueError("CP size must be positive and scheduled lengths nonnegative")
    rows = [[] for _ in range(cp_size)]
    offset = 0
    for length in query_lengths:
        width = (length + 2 * cp_size - 1) // (2 * cp_size)
        for rank in range(cp_size):
            for chunk in (rank, 2 * cp_size - 1 - rank):
                begin = min(chunk * width, length)
                end = min(begin + width, length)
                rows[rank].extend(range(offset + begin, offset + end))
        offset += length
    return [torch.tensor(rank_rows, dtype=torch.int32) for rank_rows in rows]


def prefill_ring_heap(peak, minimum=GIB, *, entry=None):
    # HBG plans the whole graph in ring zero. TMR assigns scopes by depth.
    heap = max(minimum, 1 << (peak - 1).bit_length())
    if entry is None:
        return (heap,) * 4
    scope = max(minimum, 1 << (entry - 1).bit_length())
    return (heap, scope, scope, scope)


def init_decode_handoff_state(
    prompt,
    next_token,
    limit=None,
    *,
    generation=1,
    tp_size=TP_SIZE,
    window_pages=None,
    prefix_pages=None,
):
    """Build rank-stacked decode inputs for one committed prompt and its pending sampled anchor."""
    prompt = torch.as_tensor(prompt, dtype=torch.int64)
    if prompt.ndim != 1 or tp_size not in (2, 4, 8):
        raise ValueError("Expected one prompt vector and TP2, TP4 or TP8")
    length = prompt.numel()
    if limit is None:
        limit = min(M.max_position_embeddings, length + DECODE_SEQ)
    if not length < limit <= M.max_position_embeddings:
        raise ValueError("The decode position limit must include the pending anchor")
    if (prompt < 0).any() or (prompt >= M.vocab_size).any() or not 0 <= next_token < M.vocab_size:
        raise ValueError("Prompt and anchor must be raw vocabulary IDs")
    required = (limit + BLOCK_SIZE - 1) // BLOCK_SIZE
    if prefix_pages is None:
        prefix_pages = required
    if window_pages is None:
        window_pages = _window_pages(prefix_pages)
    if prefix_pages < required or window_pages < MIN_WINDOW_TABLE_PAGES:
        raise ValueError("Insufficient pages for the requested decode capacity")

    def table(pages):
        return torch.arange(pages, dtype=torch.int32).reshape(1, 1, pages).repeat(tp_size, 1, 1)

    tokens = torch.full((tp_size, 1, DECODE_SEQ), -1, dtype=torch.int64)
    tokens[..., 0] = int(next_token)
    meta = torch.zeros((tp_size, 1, REJECTION_STATE_META_WIDTH), dtype=torch.int32)
    # Valid, generation, anchor position, committed length, draft count, limit, proposal format.
    header = torch.tensor([1, generation, length, length, 0, limit, 0], dtype=torch.int32)
    start = STATE_ENGRAM_HISTORY_START
    meta[..., :start] = header
    history = prompt[-STATE_ENGRAM_HISTORY_WIDTH:].flip(0)
    meta[..., start : start + STATE_ENGRAM_HISTORY_WIDTH] = -1
    meta[..., start : start + len(history)] = history.int()
    window = table(window_pages)
    return dict(
        slot_ids=torch.zeros((tp_size, 1), dtype=torch.int32),
        generations=torch.full((tp_size, 1), generation, dtype=torch.int32),
        state_tokens=tokens,
        state_meta=meta,
        target_window_table=window,
        target_c2a_table=table(prefix_pages),
        target_c1a_table=table(prefix_pages),
        c2a_index_block_table=table(prefix_pages),
        c1a_index_block_table=table(prefix_pages),
        state_block_table=table(1),
        draft_table=window[:, None].repeat(1, DSPARK_DRAFT_LAYERS, 1, 1),
    )


def pack_prefill_cache(values, ratio=0):
    """Encode BF16 rows in lowlat window, C1A or C2A format."""
    if values.shape[-1] != HEAD_DIM or ratio not in (0, 1, 2):
        raise ValueError("Expected 512 values and compression ratio 0, 1 or 2")
    values = values.bfloat16()
    if ratio:
        peak = values.float().unflatten(-1, (-1, 16)).abs().amax(-1)
        factors = (peak * (1.0 / 6.0)).clamp_min(2**-9).bfloat16()
        payload = pack_fp4_cache(values, factors, round_to_even=ratio == 1)
    else:
        data, codes = quantize_mxfp8_upward_e8m0(values)
        payload = data.view(torch.uint8)
        factors = (codes.short() << 7).view(torch.bfloat16)
    return torch.cat((payload, factors.view(torch.uint8)), dim=-1)


def unpack_prefill_cache(packed):
    """Materialize the BF16 workspace read by FlashMLA."""
    compressed = packed.shape[-1] == COMPRESSED_CACHE_BYTES
    payload, scales = unpack_quantized_cache(packed, compressed)
    values = unpack_fp4_e2m1(payload) if compressed else payload.float()
    return (values * scales.float().repeat_interleave(16 if compressed else 32, -1)).bfloat16()


def golden_tp_o_proj(payload, scales, wo_a, wo_a_scale, wo_b, wo_b_scale):
    """Project FlashMLA bytes, dropping each sender's scale padding independently."""
    rows, width = payload.shape
    tp = WIDTH // width
    if width * tp != WIDTH or tp not in (2, 4, 8) or rows % tp or scales.shape[1] % tp:
        raise ValueError("Inconsistent sequence shards")
    codes = scales.reshape(width // 64, tp, -1)[:, :, : rows // tp]
    codes = codes.permute(1, 2, 0).contiguous().view(torch.uint8).reshape(rows, width // MX_GROUP)
    factors = decode_e8m0(codes)
    weights = unpack_fp8_nz(wo_a).float().unflatten(0, (-1, MX_GROUP))
    gains = decode_e8m0(unpack_mx_b_scale(wo_a_scale))
    groups = []
    for bank in range(width // 4096):
        span = slice(bank * 128, (bank + 1) * 128)
        x = payload[:, bank * 4096 : (bank + 1) * 4096].float().unflatten(-1, (128, MX_GROUP))
        partial = torch.einsum("mgk,gkn->mgn", x, weights[span])
        scaled = partial * factors[:, span, None] * gains[span]
        groups.append(scaled.sum(1).bfloat16())
    latent = torch.cat(groups, dim=-1)
    return golden_mxfp8_linear_grouped_sum(
        latent, unpack_fp8_nz(wo_b), wo_b_scale, output_dtype=torch.bfloat16
    )
