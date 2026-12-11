# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Unified 64-layer Qwen3.8-27B TP2 BF16 prefill/decode and fused MTP3 host entries."""

import pypto.language as pl
import pypto.language.distributed as pld

from config import (
    B,
    DECISION_ROWS,
    GDN_SNAP_ROWS,
    L,
    MIXED_MLP_DOWN_PIPELINE_MIN_ROWS,
    MIXED_ROW_BAND_MIN_ROWS,
    MIXED_WIDE_RMS_MIN_ROWS,
    POOL,
    PROJECTION_WINDOW_ROWS,
    R,
    STATE_SLOTS,
    TABLE,
)
from embedding import embed
from ffn import (
    ffn_gate_up_nz,
    ffn_gate_up_nz_m128,
    ffn_gate_up_nz_m16_active,
    ffn_gate_up_nz_m16_tail,
    ffn_gate_up_nz_prefill,
    mlp_down_decode_band,
    mlp_partial_scratch,
)
from full_attn_layer import (
    full_attention_scratch,
    full_attention_scratch_split_qkv,
)
from gdn_layer import (
    conv_update,
    delta_ab_decode,
    delta_ab_prefill_projection,
    delta_ab_prefill_tiles,
    delta_core_batched_prefill,
    delta_gate,
    delta_gate_mixed,
    delta_gate_prefill,
    delta_normalize,
    delta_normalize_short_qk,
    delta_parameters,
    delta_serial_prefix_gated,
    delta_zero_padding,
    make_gdn_prefill_constants,
)
from linear import (
    attention_output_decode,
    attention_partial_bf16,
    linear_bf16,
    linear_bf16_bands,
    linear_bf16_m16,
    linear_bf16_m16_tail,
    linear_bf16_mixed_tail,
    linear_bf16_qz_decode_fixpipe,
    linear_bf16_qz_fused,
    linear_bf16_with_wide_prefill,
    linear_down_pair_bf16,
    linear_down_unpaired_m128_bf16,
    linear_gdn_qz_synced,
    linear_partial,
    linear_partial_bands,
    linear_partial_m128_ffn_wide,
    linear_partial_m16,
    linear_partial_m16_ffn_tail,
    linear_projection_pair_m128,
)
from lm_head import (
    packed_greedy_inline,
    target_lm_head,
)
from mtp import (
    draft_after_verify_body,
    seed_drafter_mixed_cache,
)
from norm_comm import (
    mixed_attention_fixpipe,
    mixed_mlp_down_fixpipe,
    mixed_mlp_down_reduce,
    prefill_gdn_projection_to_tp,
    residual_add,
    residual_add_rms_norm,
    rms_norm,
    tp_finish,
    tp_sum_rounded,
    tp_sum_row_groups,
    tp_sum_scatter_gather,
    tp_sum_short,
    tp_sum_with_epilogue,
    zero_tail,
)
from mtp import drafter_mtp3_host
from state_ops import (
    cache_copy_pages_host,
    prefix_restore_host,
    restore_host,
    zero_state_host,
)

@pl.jit.inline(auto_scope=False)
def model_fwd_body(input_ids: pl.Tensor[[R], pl.INT32], embedding: pl.Tensor[[248320, 5120], pl.BF16], final_gamma: pl.Tensor[[1, 5120], pl.FP32], lm_head: pl.Tensor[[124160, 5120], pl.BF16], input_gamma: pl.Tensor[[64, 5120], pl.FP32], post_gamma: pl.Tensor[[64, 5120], pl.FP32], mlp_gate_up: pl.Tensor[[64, 17408, 5120], pl.BF16, pl.NZ], mlp_down: pl.Tensor[[327680, 8704], pl.BF16], delta_qkv: pl.Tensor[[245760, 5120], pl.BF16], delta_z: pl.Tensor[[147456, 5120], pl.BF16], delta_out: pl.Tensor[[245760, 3072], pl.BF16], delta_a: pl.Tensor[[6144, 5120], pl.BF16], delta_b: pl.Tensor[[6144, 5120], pl.BF16], delta_conv: pl.Tensor[[192, 5120], pl.BF16], delta_a_log: pl.Tensor[[48, 32], pl.BF16], delta_dt_bias: pl.Tensor[[48, 32], pl.BF16], delta_norm: pl.Tensor[[48, 128], pl.BF16], full_qkv: pl.Tensor[[114688, 5120], pl.BF16], full_q_gamma: pl.Tensor[[16, 256], pl.FP32], full_k_gamma: pl.Tensor[[16, 256], pl.FP32], full_out: pl.Tensor[[81920, 3072], pl.BF16], mtp_fc: pl.Tensor[[5120, 5120], pl.BF16], mtp_embedding_gamma: pl.Tensor[[1, 5120], pl.FP32], mtp_hidden_gamma: pl.Tensor[[1, 5120], pl.FP32], mtp_final_gamma: pl.Tensor[[1, 5120], pl.FP32], mtp_input_gamma: pl.Tensor[[1, 5120], pl.FP32], mtp_post_gamma: pl.Tensor[[1, 5120], pl.FP32], mtp_q_gamma: pl.Tensor[[1, 256], pl.FP32], mtp_k_gamma: pl.Tensor[[1, 256], pl.FP32], mtp_q: pl.Tensor[[6144, 5120], pl.BF16], mtp_k: pl.Tensor[[512, 5120], pl.BF16], mtp_v: pl.Tensor[[512, 5120], pl.BF16], mtp_out: pl.Tensor[[5120, 3072], pl.BF16], mtp_mlp_gate: pl.Tensor[[8704, 5120], pl.BF16], mtp_mlp_up: pl.Tensor[[8704, 5120], pl.BF16], mtp_mlp_down: pl.Tensor[[5120, 8704], pl.BF16], counts: pl.Tensor[[B], pl.INT32], row_offsets: pl.Tensor[[B], pl.INT32], row_sequences: pl.Tensor[[R], pl.INT32], positions: pl.Tensor[[B], pl.INT32], slot_ids: pl.Tensor[[B], pl.INT32], cos: pl.Tensor[[R, 64], pl.BF16], sin: pl.Tensor[[R, 64], pl.BF16], block_tables: pl.Tensor[[32, TABLE], pl.INT32], conv_states: pl.InOut[pl.Tensor[[STATE_SLOTS, 48, 4, 5120], pl.BF16]], recurrent_states: pl.InOut[pl.Tensor[[STATE_SLOTS, 48, 24, 128, 128], pl.FP32]], key_pool: pl.InOut[pl.Tensor[[17, 2, POOL, 128, 256], pl.BF16]], value_pool: pl.InOut[pl.Tensor[[17, 2, POOL, 128, 256], pl.BF16]], conv_snapshots: pl.InOut[pl.Tensor[[4, STATE_SLOTS, 48, 4, 5120], pl.BF16]], recurrent_snapshots: pl.InOut[pl.Tensor[[1, STATE_SLOTS, 48, 3504, 128], pl.FP32]], hidden_out: pl.Out[pl.Tensor[[R, 5120], pl.BF16]], logits_out: pl.Out[pl.Tensor[[L, 124160], pl.BF16]], snapshot_mode: pl.Scalar[pl.INT32], comm_data: pld.DistributedTensor[[16384, 5120], pl.FP32], comm_signals: pld.DistributedTensor[[2, 1], pl.INT32], rank: pl.Scalar[pl.INT32], max_count: pl.Scalar[pl.INT32],
              decision_valid: pl.Tensor[[L], pl.INT32],
              decision_out: pl.Out[pl.Tensor[[L, 16], pl.FP32]],
              verify_mode: pl.Scalar[pl.INT32],
              qkv_mode: pl.Scalar[pl.INT32],
              verify_data: pld.DistributedTensor[[DECISION_ROWS, 8], pl.FP32],
              projection_window: pld.DistributedTensor[[PROJECTION_WINDOW_ROWS, 5120], pl.BF16],
              verify_signal: pld.DistributedTensor[[2, 1], pl.INT32],
              short_signals: pld.DistributedTensor[[2, 512], pl.INT32],
              global_tokens: pl.Out[pl.Tensor[[DECISION_ROWS], pl.INT32]],
              accepted_counts: pl.Out[pl.Tensor[[B], pl.INT32]],
              accepted_tokens: pl.Out[pl.Tensor[[B, 4], pl.INT32]]):
    rows = pl.tensor.dim(input_ids, 0)
    c16_batch = pl.tensor.dim(counts, 0)
    full_decode_qz = 0
    if verify_mode == 1:
        if c16_batch == 32:
            if rows == 128:
                full_decode_qz = 1
    with pl.scope():
        if rows == 16:
            last = pl.tensor.dim(counts, 0) - 1
            active_rows = pl.cast(pl.read(row_offsets, [last]) + pl.read(counts, [last]), pl.INDEX)
        else:
            active_rows = rows
        short_decode = 0
        rowwise_tp = 0
        if verify_mode == 1:
            if rows == 16:
                rowwise_tp = 1
                if c16_batch == 1:
                    short_decode = 1
        wide_decode_projections = 0
        grouped_decode_tp = 0
        if verify_mode == 1:
            wide_decode_projections = 1
            if rows >= 32:
                grouped_decode_tp = 1
        full_m16_decode = 0
        single_tile_m48_decode = 0
        if verify_mode == 1:
            if rows == 16:
                full_m16_decode = 1
            elif rows == 48:
                single_tile_m48_decode = 1
        use_prefill_pair_qz = 0
        if verify_mode == 0:
            if c16_batch == 1:
                if rows >= 512:
                    if rows < 2048:
                        if rows % 256 == 0:
                            use_prefill_pair_qz = 1
        standard_tp = 0
        if rowwise_tp == 0:
            if grouped_decode_tp == 0:
                standard_tp = 1
        if rowwise_tp == 1:
            attention_rows = active_rows
        else:
            attention_rows = rows
        use_large_mixed = 0
        if verify_mode == 2:
            if rows >= MIXED_ROW_BAND_MIN_ROWS:
                use_large_mixed = 1
        use_small_mixed_bands = 0
        if verify_mode == 2:
            if rows >= 256:
                if rows < MIXED_ROW_BAND_MIN_ROWS:
                    use_small_mixed_bands = 1
            elif rows >= 128:
                # One 128-row band and at most two 16-row tail blocks.
                if rows <= 160:
                    use_small_mixed_bands = 1
                elif rows % 32 != 0:
                    # Avoid loading the same weights for every M16 row group.
                    use_small_mixed_bands = 1
        scatter_small_mixed_tp = 0
        if use_small_mixed_bands == 1:
            if rows >= 512:
                scatter_small_mixed_tp = 1
        standard_mlp_tp = standard_tp - scatter_small_mixed_tp
        normalize_in_gdn_pack = use_large_mixed + use_small_mixed_bands + use_prefill_pair_qz
        normalize_decode_conv = 0
        if verify_mode == 1:
            if max_count <= 4:
                normalize_decode_conv = 1
        split_mlp_down = 0
        if use_large_mixed == 1:
            if rows >= MIXED_MLP_DOWN_PIPELINE_MIN_ROWS:
                split_mlp_down = 1
        direct_attention = split_mlp_down
        if use_large_mixed == 1:
            # A full M128 band can be written directly without a separate
            # small-row publication task.
            if rows % 128 == 0:
                direct_attention = 1
        tp_epochs_per_layer = 2 + split_mlp_down
        separate_gdn_parameters = 0
        if use_large_mixed == 1:
            # The fused epilogue fills the cores more efficiently at the
            # full row capacity of the distributed projection window.
            if rows < PROJECTION_WINDOW_ROWS:
                separate_gdn_parameters = 1
        c64_inclusive, c64_strict, c64_identity = make_gdn_prefill_constants(max_count)
        wide_rms = 0
        if use_large_mixed == 1:
            if rows >= MIXED_WIDE_RMS_MIN_ROWS:
                wide_rms = 1
        normalized = pl.create_tensor([rows, 5120], dtype=pl.BF16)
        attention_partial = pl.create_tensor([rows, 5120], dtype=pl.FP32)
        attention_output = pl.create_tensor([rows, 5120], dtype=pl.BF16)
        residual = pl.create_tensor([rows, 5120], dtype=pl.BF16)
        post_norm = pl.create_tensor([rows, 5120], dtype=pl.BF16)
        mlp_part = pl.create_tensor([rows, 5120], dtype=pl.FP32)
        projected = pl.create_tensor([rows, 5120], dtype=pl.BF16)
        z = pl.create_tensor([rows, 3072], dtype=pl.BF16)
        a = pl.create_tensor([rows, 128], dtype=pl.BF16)
        b = pl.create_tensor([rows, 128], dtype=pl.BF16)
        convolved = pl.create_tensor([rows, 5120], dtype=pl.BF16)
        core = pl.create_tensor([rows, 3072], dtype=pl.BF16)
        decay_values = pl.create_tensor([rows, 32], dtype=pl.FP32)
        beta_values = pl.create_tensor([rows, 32], dtype=pl.FP32)
        qn = pl.create_tensor([rows, 1024], dtype=pl.FP32)
        kn = pl.create_tensor([rows, 1024], dtype=pl.FP32)
        gated = pl.create_tensor([rows, 3072], dtype=pl.BF16)
        attn_qkv = pl.create_tensor([rows, 7168], dtype=pl.BF16)
        attn_qp = pl.create_tensor([rows, 6144], dtype=pl.BF16)
        attn_kp = pl.create_tensor([rows, 512], dtype=pl.BF16)
        attn_vp = pl.create_tensor([rows, 512], dtype=pl.BF16)
        attn_q = pl.create_tensor([rows, 3072], dtype=pl.BF16)
        attn_k = pl.create_tensor([rows, 512], dtype=pl.BF16)
        attn_gate = pl.create_tensor([rows, 3072], dtype=pl.BF16)
        attn_attended = pl.create_tensor([rows, 3072], dtype=pl.BF16)
        ff_middle = pl.create_tensor([rows, 8704], dtype=pl.BF16)
        fused_input_norms = 0
        if rows <= 128:
            fused_input_norms = 63
        for layer in pl.range(64):
            if layer == 0:
                embed(input_ids, embedding, row_sequences, hidden_out)
            gamma = pl.slice(input_gamma, [1, 5120], [layer, 0])
            post = pl.slice(post_gamma, [1, 5120], [layer, 0])
            gdn_direct_fp32 = 0
            if use_prefill_pair_qz == 1:
                if layer % 4 != 3:
                    gdn_direct_fp32 = 1
            with pl.scope():
                if wide_rms == 1:
                    rms_norm(hidden_out, gamma, normalized, 512)
                elif layer == 0:
                    # The first norm also initializes the packed padding rows.
                    rms_norm(hidden_out, gamma, normalized, 128)
                elif layer > fused_input_norms:
                    rms_norm(hidden_out, gamma, normalized, 128)
                if layer % 4 != 3:
                    linear = layer - layer // 4
                    qw = pl.slice(delta_qkv, [5120, 5120], [linear * 5120, 0])
                    zw = pl.slice(delta_z, [3072, 5120], [linear * 3072, 0])
                    aw = pl.slice(delta_a, [128, 5120], [linear * 128, 0])
                    bw = pl.slice(delta_b, [128, 5120], [linear * 128, 0])
                    cw = pl.slice(delta_conv, [4, 5120], [linear * 4, 0])
                    al = pl.slice(delta_a_log, [1, 32], [linear, 0])
                    dt = pl.slice(delta_dt_bias, [1, 32], [linear, 0])
                    nw = pl.slice(delta_norm, [1, 128], [linear, 0])
                    ow = pl.slice(delta_out, [5120, 3072], [linear * 5120, 0])
                    if use_large_mixed == 1:
                        linear_gdn_qz_synced(normalized, qw, zw, projected, z)
                    elif use_small_mixed_bands == 1:
                        linear_bf16_bands(normalized, qw, projected, 5120, 5120)
                        linear_bf16_bands(normalized, zw, z, 3072, 5120)
                    elif wide_decode_projections == 1:
                        if rows == 16:
                            linear_bf16_qz_decode_fixpipe(normalized, qw, zw, projected, z, 16)
                        elif rows == 32:
                            linear_bf16_qz_decode_fixpipe(normalized, qw, zw, projected, z, 32)
                        elif rows == 48:
                            linear_bf16_qz_decode_fixpipe(normalized, qw, zw, projected, z, 48)
                        elif rows == 64:
                            linear_bf16_qz_decode_fixpipe(normalized, qw, zw, projected, z, 64)
                        elif rows == 80:
                            linear_bf16_qz_decode_fixpipe(normalized, qw, zw, projected, z, 80)
                        elif rows == 96:
                            linear_bf16_qz_decode_fixpipe(normalized, qw, zw, projected, z, 96)
                        elif rows == 112:
                            linear_bf16_qz_decode_fixpipe(normalized, qw, zw, projected, z, 112)
                        else:
                            linear_bf16_qz_decode_fixpipe(normalized, qw, zw, projected, z, 128)
                    else:
                        if use_prefill_pair_qz == 1:
                            # Reuse each Q/Z weight tile across two M128 row tiles.
                            linear_projection_pair_m128(normalized, qw, projected, False, 5120, 5120)
                            linear_projection_pair_m128(normalized, zw, z, False, 3072, 5120)
                        elif rows % 32 == 0:
                            if rows < 2048:
                                linear_bf16_qz_fused(normalized, qw, zw, projected, z, m_tile=32)
                            else:
                                linear_bf16_with_wide_prefill(normalized, qw, projected, verify_mode, 5120, 5120)
                                linear_bf16_with_wide_prefill(normalized, zw, z, verify_mode, 3072, 5120)
                        else:
                            if short_decode == 1:
                                linear_bf16_m16(normalized, qw, projected, True, 5120, 5120)
                            else:
                                linear_bf16_with_wide_prefill(normalized, qw, projected, verify_mode, 5120, 5120)
                            linear_bf16_with_wide_prefill(normalized, zw, z, verify_mode, 3072, 5120)
                    if separate_gdn_parameters == 1:
                        # Keep the Cube projection independent from the vector
                        # epilogue so Q/K/V and Z do not park AIV lanes.
                        delta_ab_prefill_projection(normalized, aw, bw, a, b, 0, rows // 64, 64)
                        if rows % 64 != 0:
                            delta_ab_prefill_projection(normalized, aw, bw, a, b,
                                                        rows // 64 * 64, rows % 64 // 16, 16)
                        if rows % 32 == 0:
                            delta_parameters(a, b, al, dt, decay_values, beta_values, 32)
                        else:
                            delta_parameters(a, b, al, dt, decay_values, beta_values, 16)
                    elif rows >= 2048:
                        # Only the first 32 A/B columns feed the GDN parameters.
                        delta_ab_prefill_tiles(normalized, aw, bw, al, dt, decay_values, beta_values,
                                               0, rows // 64, 64)
                        if rows % 64 != 0:
                            delta_ab_prefill_tiles(normalized, aw, bw, al, dt, decay_values, beta_values,
                                                   rows // 64 * 64, rows % 64 // 16, 16)
                    elif grouped_decode_tp == 1:
                        if rows % 32 == 0:
                            delta_ab_prefill_tiles(normalized, aw, bw, al, dt, decay_values, beta_values,
                                                   0, rows // 32, 32)
                        else:
                            delta_ab_prefill_tiles(normalized, aw, bw, al, dt, decay_values, beta_values,
                                                   0, rows // 16, 16)
                    else:
                        if short_decode == 1:
                            delta_ab_decode(normalized, aw, bw, a, b)
                        else:
                            linear_bf16(normalized, aw, a, 128, 5120)
                            linear_bf16(normalized, bw, b, 128, 5120)
                        delta_parameters(a, b, al, dt, decay_values, beta_values, 16)
                    conv_update(projected, cw, counts, row_offsets, slot_ids, conv_states, conv_snapshots, convolved, linear,
                                snapshot_mode, max_count, short_decode, normalize_decode_conv, qn, kn,
                                full_decode_qz, use_large_mixed)
                    if normalize_decode_conv == 0:
                        if normalize_in_gdn_pack == 1:
                            delta_normalize_short_qk(convolved, qn, kn, counts, row_offsets)
                        else:
                            delta_normalize(convolved, qn, kn, attention_rows)
                    if verify_mode == 1:
                        if full_decode_qz == 1:
                            delta_serial_prefix_gated(convolved, qn, kn, decay_values, beta_values, counts, row_offsets,
                                                slot_ids, recurrent_states, recurrent_snapshots, gated,
                                                linear, snapshot_mode, accepted_counts, z, nw, compress_third=False)
                        else:
                            delta_serial_prefix_gated(convolved, qn, kn, decay_values, beta_values, counts, row_offsets,
                                                slot_ids, recurrent_states, recurrent_snapshots, gated,
                                                linear, snapshot_mode, accepted_counts, z, nw, compress_third=True)
                        if short_decode == 0:
                            delta_zero_padding(gated, counts, row_offsets)
                    else:
                        delta_core_batched_prefill(
                            convolved, qn, kn, decay_values, beta_values, counts, row_offsets,
                            slot_ids, recurrent_states, recurrent_snapshots, core, linear, snapshot_mode,
                            max_count, short_decode, accepted_counts, c64_inclusive, c64_strict, c64_identity, normalize_in_gdn_pack,
                        )
                        gate_rows = 16
                        if rows >= 2048:
                            if rows % 32 == 0:
                                gate_rows = 32
                        if gate_rows == 32:
                            if use_large_mixed == 1:
                                delta_gate_mixed(core, z, nw, gated, attention_rows)
                            else:
                                delta_gate_prefill(core, z, nw, gated, attention_rows)
                        else:
                            delta_gate(core, z, nw, gated, attention_rows)
                    if short_decode == 1:
                        linear_partial_m16(gated, ow, attention_partial, active_rows, True, 5120, 3072)
                    elif wide_decode_projections == 1:
                        attention_output_decode(gated, ow, attention_partial)
                    elif use_large_mixed == 1:
                        if direct_attention == 1:
                            mixed_attention_fixpipe(gated, ow, projection_window, comm_signals, residual,
                                                     hidden_out, rank, layer * tp_epochs_per_layer + 1)
                        else:
                            attention_partial_bf16(gated, ow, attention_output)
                    elif use_small_mixed_bands == 1:
                        linear_partial_bands(gated, ow, attention_partial, 5120, 3072)
                    elif gdn_direct_fp32 == 1:
                        prefill_gdn_projection_to_tp(
                            gated, ow, attention_output, comm_data, comm_signals, rank, layer * 2 + 1)
                    else:
                        linear_partial(gated, ow, attention_partial, 5120, 3072)
                else:
                    full = layer // 4
                    full_qkvw = pl.slice(full_qkv, [7168, 5120], [full * 7168, 0])
                    full_qg = pl.slice(full_q_gamma, [1, 256], [full, 0])
                    full_kg = pl.slice(full_k_gamma, [1, 256], [full, 0])
                    full_ow = pl.slice(full_out, [5120, 3072], [full * 5120, 0])
                    split_qkv = 1
                    if qkv_mode == 0:
                        split_qkv = 0
                    if rows >= 2048:
                        split_qkv = 0
                    if wide_decode_projections == 1:
                        split_qkv = 0
                    if split_qkv == 0:
                        full_attention_scratch(normalized, full_qkvw, full_qg, full_kg, full_ow, cos, sin, counts, row_offsets, positions, slot_ids, block_tables, key_pool, value_pool, attention_partial, full, 0, attn_qkv, attn_q, attn_k, attn_gate, attn_attended, wide_decode_projections, verify_mode, attention_output, use_large_mixed, direct_attention)
                        if direct_attention == 1:
                            mixed_attention_fixpipe(attn_attended, full_ow, projection_window, comm_signals, residual,
                                                     hidden_out, rank, layer * tp_epochs_per_layer + 1)
                    else:
                        full_attention_scratch_split_qkv(normalized, full_qkvw, full_qg, full_kg, full_ow, cos, sin, counts, row_offsets, positions, slot_ids, block_tables, key_pool, value_pool, attention_partial, full, 0, attn_qp, attn_kp, attn_vp, attn_q, attn_k, attn_gate, attn_attended, verify_mode, use_small_mixed_bands)
            if rowwise_tp == 1:
                residual, post_norm = tp_sum_short(
                    attention_partial, comm_data, short_signals, residual, rank, layer * 2 + 1,
                    attention_rows, hidden_out, post, post_norm, normalize=True,
                )
            elif grouped_decode_tp == 1:
                residual, post_norm = tp_sum_row_groups(
                    attention_partial, comm_data, short_signals, residual,
                    rank, layer * 2 + 1, hidden_out, post, post_norm, 1,
                )
            elif scatter_small_mixed_tp == 1:
                tp_sum_scatter_gather(attention_partial, hidden_out, residual, comm_data,
                                      comm_signals, rank, layer * 2 + 1)
                rms_norm(residual, post, post_norm, 128)
            elif use_large_mixed == 1:
                if direct_attention == 0:
                    tp_sum_rounded(attention_output, comm_data, comm_signals, residual,
                                   rank, layer * tp_epochs_per_layer + 1, rows, hidden_out,
                                   add_residual=True, reduce_stages=2)
                if wide_rms == 1:
                    rms_norm(residual, post, post_norm, 512)
                else:
                    rms_norm(residual, post, post_norm, 128)
            else:
                if gdn_direct_fp32 == 0:
                    tp_sum_with_epilogue(attention_partial, comm_data, comm_signals, attention_output,
                                         rank, layer * 2 + 1, attention_rows, attention_output,
                                         add_residual=False, fuse_publish=False, clear_draft_tail=False,
                                         prefer_full_rows=pl.max(use_small_mixed_bands, use_prefill_pair_qz * 2))
                if rows <= 128:
                    residual_add_rms_norm(hidden_out, attention_output, post, residual, post_norm,
                                          attention_rows, add_residual=True)
                else:
                    residual_add(hidden_out, attention_output, residual, 16, False)
                    rms_norm(residual, post, post_norm, 128)
            gate_up_weight = pl.slice(mlp_gate_up, [1, 17408, 5120], [layer, 0, 0])
            down_weight = pl.slice(mlp_down, [5120, 8704], [layer * 5120, 0])
            use_packed_down = 0
            if rows >= 2048:
                if rows % 256 == 0:
                    use_packed_down = 1
                elif verify_mode == 2:
                    use_packed_down = 1
            use_fixpipe_down = 0
            if use_large_mixed == 1:
                if split_mlp_down == 0:
                    if rows >= 8192:
                        if rows % 256 < 128:
                            use_fixpipe_down = 1
            if use_fixpipe_down == 1:
                with pl.scope():
                    direct_middle = pl.create_tensor([rows, 8704], dtype=pl.BF16)
                    ffn_gate_up_nz(post_norm, gate_up_weight, direct_middle, use_large_mixed)
                    mixed_mlp_down_fixpipe(direct_middle, down_weight, projection_window, comm_signals,
                                           hidden_out, residual, rank, layer * 2 + 2)
            if split_mlp_down == 1:
                with pl.scope():
                    split_middle = pl.create_tensor([rows, 8704], dtype=pl.BF16)
                    ffn_gate_up_nz(post_norm, gate_up_weight, split_middle, use_large_mixed)
                    mixed_mlp_down_reduce(split_middle, down_weight, projection_window, comm_signals,
                                          hidden_out, residual, rank, layer * 3 + 2)
            if use_fixpipe_down == 0:
                if split_mlp_down == 0:
                    if use_packed_down == 1:
                        with pl.scope():
                            # Fixpipe applies the same BF16 rounding as the TP publisher.
                            rounded_partial = pl.create_tensor([rows, 5120], dtype=pl.BF16)
                            ffn_gate_up_nz(post_norm, gate_up_weight, ff_middle, use_large_mixed)
                            if use_large_mixed == 1:
                                linear_projection_pair_m128(ff_middle, down_weight, rounded_partial, True, 5120, 8704)
                            else:
                                linear_down_pair_bf16(ff_middle, down_weight, rounded_partial)
                            if rows % 256 >= 128:
                                linear_down_unpaired_m128_bf16(ff_middle, down_weight, rounded_partial)
                            if rows % 128 != 0:
                                if use_large_mixed == 1:
                                    linear_bf16_mixed_tail(ff_middle, down_weight, rounded_partial, 5120, 8704)
                                else:
                                    linear_bf16_m16_tail(ff_middle, down_weight, rounded_partial, 5120, 8704)
                            if use_large_mixed == 1:
                                tp_sum_rounded(rounded_partial, comm_data, comm_signals, hidden_out,
                                               rank, layer * 2 + 2, rows, residual, add_residual=True, reduce_stages=2)
                            else:
                                tp_sum_rounded(rounded_partial, comm_data, comm_signals, hidden_out,
                                               rank, layer * 2 + 2, rows, residual, add_residual=True, reduce_stages=1)
                    else:
                        if active_rows < rows:
                            with pl.scope():
                                ffn_gate_up_nz_m16_active(post_norm, gate_up_weight, ff_middle, active_rows)
                                linear_partial_m16(ff_middle, down_weight, mlp_part, active_rows, True, 5120, 8704)
                        elif use_small_mixed_bands == 1:
                            with pl.scope():
                                ffn_gate_up_nz_prefill(post_norm, gate_up_weight, ff_middle, 24)
                                if rows % 128 == 96:
                                    ffn_gate_up_nz_m128(post_norm, gate_up_weight, ff_middle, 32, 64, 96, tail_only=True)
                                elif rows % 128 == 112:
                                    ffn_gate_up_nz_m128(post_norm, gate_up_weight, ff_middle, 16, 64, 112, tail_only=True)
                                elif rows % 128 != 0:
                                    ffn_gate_up_nz_m16_tail(post_norm, gate_up_weight, ff_middle)
                            with pl.scope():
                                linear_partial_m128_ffn_wide(ff_middle, down_weight, mlp_part)
                                if rows % 128 == 96:
                                    mlp_down_decode_band(ff_middle, down_weight, mlp_part, 96, rows // 128 * 128)
                                elif rows % 128 == 112:
                                    mlp_down_decode_band(ff_middle, down_weight, mlp_part, 112, rows // 128 * 128)
                                elif rows % 128 != 0:
                                    linear_partial_m16_ffn_tail(ff_middle, down_weight, mlp_part, 5120, 8704)
                        elif full_m16_decode == 1:
                            with pl.scope():
                                ffn_gate_up_nz_m16_active(post_norm, gate_up_weight, ff_middle, active_rows)
                            with pl.scope():
                                mlp_down_decode_band(ff_middle, down_weight, mlp_part, 16, 0)
                        elif single_tile_m48_decode == 1:
                            # Reuse each weight panel across all three M16 row groups.
                            with pl.scope():
                                ffn_gate_up_nz_m128(post_norm, gate_up_weight, ff_middle, 16, 64, 48, tail_only=False)
                            with pl.scope():
                                mlp_down_decode_band(ff_middle, down_weight, mlp_part, 48, 0)
                        else:
                            mlp_partial_scratch(post_norm, gate_up_weight, down_weight, mlp_part, ff_middle,
                                                full_decode_qz, grouped_decode_tp, use_prefill_pair_qz)
                        # The projection and collective produce only the packed prefix on the M16 path.
                        if standard_mlp_tp == 1:
                            tp_sum_with_epilogue(mlp_part, comm_data, comm_signals, hidden_out, rank, layer * 2 + 2,
                                                 active_rows, residual, add_residual=True, fuse_publish=False,
                                                 clear_draft_tail=False, prefer_full_rows=pl.max(use_small_mixed_bands, use_prefill_pair_qz * 2))
            if scatter_small_mixed_tp == 1:
                with pl.scope():
                    tp_sum_scatter_gather(mlp_part, residual, hidden_out, comm_data,
                                          comm_signals, rank, layer * 2 + 2)
            if grouped_decode_tp == 1:
                next_gamma = pl.slice(input_gamma, [1, 5120], [pl.min(layer + 1, 63), 0])
                normalize_next = pl.cast(0, pl.INT32)
                if layer < fused_input_norms:
                    normalize_next = pl.cast(1, pl.INT32)
                tp_sum_row_groups(
                    mlp_part, comm_data, short_signals, hidden_out, rank, layer * 2 + 2,
                    residual, next_gamma, normalized, normalize_next,
                )
            if rowwise_tp == 1:
                tp_sum_short(
                    mlp_part, comm_data, short_signals, hidden_out, rank, layer * 2 + 2,
                    active_rows, residual, post, post_norm, normalize=False,
                )
            if grouped_decode_tp == 0:
                if layer < fused_input_norms:
                    next_gamma = pl.slice(input_gamma, [1, 5120], [layer + 1, 0])
                    residual_add_rms_norm(hidden_out, hidden_out, next_gamma, hidden_out, normalized,
                                          active_rows, add_residual=False)
        if wide_rms == 1:
            rms_norm(hidden_out, final_gamma, hidden_out, 512)
        else:
            rms_norm(hidden_out, final_gamma, hidden_out, 128)
        zero_tail(hidden_out, counts, row_offsets, 5120)
        target_lm_head(hidden_out, counts, row_offsets, lm_head, logits_out, full_decode_qz)
        if scatter_small_mixed_tp == 1:
            with pl.at(level=pl.Level.CORE_GROUP, name_hint='tp_gather_reset', allow_early_resolve=False):
                pld.system.wait(comm_signals, offsets=[1 - rank, 0], expected=64 * 2 * 4, cmp=pld.WaitCmp.Ge)
                pld.system.notify(comm_signals, peer=rank, offsets=[1 - rank, 0], value=0 - 64 * 2 * 4,
                                  op=pld.NotifyOp.AtomicAdd)
        elif standard_tp == 1:
            tp_finish(comm_signals, rank, 64 * tp_epochs_per_layer)
    with pl.scope():
        packed_greedy_inline(logits_out, decision_valid, decision_out, rank, 1, full_decode_qz)
    if verify_mode != 0:
        with pl.at(level=pl.Level.CORE_GROUP, name_hint='qwen_verify_reuse', allow_early_resolve=False) as reuse:
            for peer in pl.range(2):
                pld.system.wait(verify_signal, offsets=[peer, 0], expected=0, cmp=pld.WaitCmp.Ge)
        decision_rows = pl.tensor.dim(decision_out, 0)
        with pl.spmd(1, name_hint='qwen_verify_publish', deps=[reuse]) as publish:
            for row in pl.range(pl.tile.get_block_idx(), DECISION_ROWS, 1):
                record = pl.tile.full([1, 8], dtype=pl.FP32, value=0.0)
                if row < decision_rows:
                    pl.tile.write(record, [0, 0], pl.read(decision_out, [row, 0]))
                    pl.tile.write(record, [0, 1], pl.read(decision_out, [row, 1]))
                else:
                    pl.tile.write(record, [0, 0], pl.cast(-1.0, pl.FP32))
                pld.tile.remote_store(record, verify_data, peer=rank, offsets=[row, 0])
        with pl.at(level=pl.Level.CORE_GROUP, name_hint='qwen_verify_ready', deps=[publish]) as ready:
            for peer in pl.range(2):
                pld.system.notify(verify_signal, peer=peer, offsets=[rank, 0], value=1, op=pld.NotifyOp.AtomicAdd)
        with pl.at(level=pl.Level.CORE_GROUP, name_hint='qwen_verify_wait', deps=[ready], allow_early_resolve=False) as wait:
            for peer in pl.range(2):
                pld.system.wait(verify_signal, offsets=[peer, 0], expected=1, cmp=pld.WaitCmp.Ge)
        with pl.spmd(1, name_hint='qwen_verify_reduce', deps=[wait]) as reduce:
            for row in pl.range(pl.tile.get_block_idx(), DECISION_ROWS, 1):
                best_score = pl.cast(-3.4028234663852886e38, pl.FP32)
                best_token = pl.cast(-1, pl.INT32)
                for peer in pl.range(2):
                    remote = pld.tile.remote_load(verify_data, peer=peer, offsets=[row, 0], shape=[1, 8])
                    token = pl.cast(pl.tile.read(remote, [0, 0]), pl.INT32)
                    score = pl.tile.read(remote, [0, 1])
                    if token >= 0:
                        if best_token < 0 or score > best_score:
                            best_score = score
                            best_token = token
                        elif score == best_score:
                            best_token = pl.min(best_token, token)
                pl.write(global_tokens, [row], best_token)
        with pl.at(level=pl.Level.CORE_GROUP, name_hint='qwen_verify_release', deps=[reduce]) as release:
            for peer in pl.range(2):
                pld.system.notify(verify_signal, peer=peer, offsets=[rank, 0], value=1, op=pld.NotifyOp.AtomicAdd)
        tp_finish(verify_signal, rank, 1)
        with pl.spmd(1, name_hint='qwen_verify_accept', deps=[release]) as accept:
            pl.system.cacheinvalid()
            for request in pl.range(pl.tile.get_block_idx(), pl.tensor.dim(counts, 0), 1):
                count = pl.read(counts, [request])
                offset = pl.read(row_offsets, [request])
                verify_request = pl.read(accepted_counts, [request]) >= 0
                accepted = pl.cast(0, pl.INT32)
                if verify_request and count > 0:
                    accepted = pl.cast(1, pl.INT32)
                    for step in pl.unroll(3):
                        if count > step + 1 and accepted == step + 1:
                            proposal = pl.read(input_ids, [offset + step + 1])
                            prediction = pl.read(global_tokens, [request * 4 + step])
                            if proposal == prediction:
                                accepted = pl.cast(step + 2, pl.INT32)
                    for step in pl.unroll(4):
                        value = pl.cast(-1, pl.INT32)
                        if step < accepted:
                            value = pl.read(global_tokens, [request * 4 + step])
                        pl.write(accepted_tokens, [request, step], value)
                else:
                    for step in pl.unroll(4):
                        pl.write(accepted_tokens, [request, step], pl.cast(-1, pl.INT32))
                    if not verify_request:
                        accepted = pl.cast(-1, pl.INT32)
                pl.write(accepted_counts, [request], accepted)
        state_slots = pl.tensor.dim(conv_states, 0)
        snapshot_rows = pl.reshape(recurrent_snapshots, [state_slots * 48 * GDN_SNAP_ROWS, 128])
        recurrent_rows = pl.reshape(recurrent_states, [state_slots * 48 * 24 * 128, 128])
        conv_snapshot_rows = pl.reshape(conv_snapshots, [4 * state_slots * 48 * 4, 5120])
        conv_state_rows = pl.reshape(conv_states, [state_slots * 48 * 4, 5120])
        with pl.spmd(c16_batch * 48, name_hint='qwen_verify_restore_state', deps=[accept]) as restore:
            pl.system.cacheinvalid()
            task = pl.tile.get_block_idx()
            entry = task // 48
            layer = task % 48
            slot = pl.read(slot_ids, [entry])
            count = pl.read(counts, [entry])
            accepted = pl.read(accepted_counts, [entry])
            step = pl.max(accepted - 1, pl.cast(0, pl.INT32))
            if snapshot_mode > 0 and slot >= 0 and accepted > 0 and accepted < count:
                layer_slot = slot * 48 + layer
                conv_state_row = layer_slot * 4
                if full_decode_qz == 1:
                    # The accepted window combines the first snapshot and the
                    # canonical tail. Read both before overwriting the tail.
                    first_window = pl.load(conv_snapshot_rows, [conv_state_row, 0], [4, 5120],
                                           target_memory=pl.MemorySpace.Vec)
                    final_window = pl.load(conv_state_rows, [conv_state_row, 0], [4, 5120],
                                           target_memory=pl.MemorySpace.Vec)
                    remaining = count - accepted
                    for tap in pl.range(4):
                        if tap < remaining:
                            previous_tap = pl.tile.slice(first_window, [1, 5120], [step + tap, 0])
                            pl.store(previous_tap, [conv_state_row + tap, 0], conv_state_rows)
                        else:
                            final_tap = pl.tile.slice(final_window, [1, 5120], [tap - remaining, 0])
                            pl.store(final_tap, [conv_state_row + tap, 0], conv_state_rows)
                else:
                    conv_source_row = (step * state_slots * 48 + layer_slot) * 4
                    conv_history = pl.load(conv_snapshot_rows, [conv_source_row, 0], [4, 5120],
                                           target_memory=pl.MemorySpace.Vec)
                    pl.store(conv_history, [conv_state_row, 0], conv_state_rows)
                snap_base = layer_slot * GDN_SNAP_ROWS
                state_base = layer_slot * 3072
                for value_half in pl.range(48):
                    init_s = pl.load(snapshot_rows, [snap_base + value_half * 64, 0], [64, 128],
                                     target_memory=pl.MemorySpace.Vec)
                    for tok, (prev_s,) in pl.range(accepted, init_values=(init_s,)):
                        op_row = snap_base + 3072 + (value_half * 3 + tok) * 3
                        decay = pl.load(snapshot_rows, [op_row, 0], [1, 128], target_memory=pl.MemorySpace.Vec)
                        key = pl.load(snapshot_rows, [op_row + 1, 0], [1, 128], target_memory=pl.MemorySpace.Vec)
                        factor = pl.load(snapshot_rows, [op_row + 2, 0], [1, 64], target_memory=pl.MemorySpace.Vec)
                        delta = pl.tile.reshape(factor, [64, 1])
                        decayed = pl.col_expand_mul(prev_s, decay)
                        broadcast = pl.row_expand_mul(pl.tile.full([64, 128], dtype=pl.FP32, value=1.0), delta)
                        restored, = pl.yield_(pl.add(decayed, pl.col_expand_mul(broadcast, key)))
                    pl.store(restored, [state_base + value_half * 64, 0], recurrent_rows)
    return (conv_states, recurrent_states, key_pool, value_pool, conv_snapshots, recurrent_snapshots, hidden_out, logits_out, decision_out)


@pl.jit(auto_scope=False)
def decode_target_and_draft(
    input_ids: pl.Tensor[[R], pl.INT32],
    embedding: pl.Tensor[[248320, 5120], pl.BF16],
    final_gamma: pl.Tensor[[1, 5120], pl.FP32],
    lm_head: pl.Tensor[[124160, 5120], pl.BF16],
    input_gamma: pl.Tensor[[64, 5120], pl.FP32],
    post_gamma: pl.Tensor[[64, 5120], pl.FP32],
    mlp_gate_up: pl.Tensor[[64, 17408, 5120], pl.BF16, pl.NZ],
    mlp_down: pl.Tensor[[327680, 8704], pl.BF16],
    delta_qkv: pl.Tensor[[245760, 5120], pl.BF16],
    delta_z: pl.Tensor[[147456, 5120], pl.BF16],
    delta_out: pl.Tensor[[245760, 3072], pl.BF16],
    delta_a: pl.Tensor[[6144, 5120], pl.BF16],
    delta_b: pl.Tensor[[6144, 5120], pl.BF16],
    delta_conv: pl.Tensor[[192, 5120], pl.BF16],
    delta_a_log: pl.Tensor[[48, 32], pl.BF16],
    delta_dt_bias: pl.Tensor[[48, 32], pl.BF16],
    delta_norm: pl.Tensor[[48, 128], pl.BF16],
    full_qkv: pl.Tensor[[114688, 5120], pl.BF16],
    full_q_gamma: pl.Tensor[[16, 256], pl.FP32],
    full_k_gamma: pl.Tensor[[16, 256], pl.FP32],
    full_out: pl.Tensor[[81920, 3072], pl.BF16],
    mtp_fc: pl.Tensor[[5120, 5120], pl.BF16],
    mtp_embedding_gamma: pl.Tensor[[1, 5120], pl.FP32],
    mtp_hidden_gamma: pl.Tensor[[1, 5120], pl.FP32],
    mtp_final_gamma: pl.Tensor[[1, 5120], pl.FP32],
    mtp_input_gamma: pl.Tensor[[1, 5120], pl.FP32],
    mtp_post_gamma: pl.Tensor[[1, 5120], pl.FP32],
    mtp_q_gamma: pl.Tensor[[1, 256], pl.FP32],
    mtp_k_gamma: pl.Tensor[[1, 256], pl.FP32],
    mtp_q: pl.Tensor[[6144, 5120], pl.BF16],
    mtp_k: pl.Tensor[[512, 5120], pl.BF16],
    mtp_v: pl.Tensor[[512, 5120], pl.BF16],
    mtp_out: pl.Tensor[[5120, 3072], pl.BF16],
    mtp_mlp_gate: pl.Tensor[[8704, 5120], pl.BF16],
    mtp_mlp_up: pl.Tensor[[8704, 5120], pl.BF16],
    mtp_mlp_down: pl.Tensor[[5120, 8704], pl.BF16],
    counts: pl.Tensor[[B], pl.INT32],
    row_offsets: pl.Tensor[[B], pl.INT32],
    row_sequences: pl.Tensor[[R], pl.INT32],
    positions: pl.Tensor[[B], pl.INT32],
    slot_ids: pl.Tensor[[B], pl.INT32],
    cos: pl.Tensor[[R, 64], pl.BF16],
    sin: pl.Tensor[[R, 64], pl.BF16],
    cos_step1: pl.Tensor[[R, 64], pl.BF16],
    sin_step1: pl.Tensor[[R, 64], pl.BF16],
    cos_step2: pl.Tensor[[R, 64], pl.BF16],
    sin_step2: pl.Tensor[[R, 64], pl.BF16],
    cos_step3: pl.Tensor[[R, 64], pl.BF16],
    sin_step3: pl.Tensor[[R, 64], pl.BF16],
    block_tables: pl.Tensor[[32, TABLE], pl.INT32],
    decision_valid: pl.Tensor[[L], pl.INT32],
    comm_data: pld.DistributedTensor[[16384, 5120], pl.FP32],
    comm_signals: pld.DistributedTensor[[2, 1], pl.INT32],
    verify_data: pld.DistributedTensor[[DECISION_ROWS, 8], pl.FP32],
    projection_window: pld.DistributedTensor[[PROJECTION_WINDOW_ROWS, 5120], pl.BF16],
    verify_signal: pld.DistributedTensor[[2, 1], pl.INT32],
    short_signals: pld.DistributedTensor[[2, 512], pl.INT32],
    conv_states: pl.InOut[pl.Tensor[[STATE_SLOTS, 48, 4, 5120], pl.BF16]],
    recurrent_states: pl.InOut[pl.Tensor[[STATE_SLOTS, 48, 24, 128, 128], pl.FP32]],
    key_pool: pl.InOut[pl.Tensor[[17, 2, POOL, 128, 256], pl.BF16]],
    value_pool: pl.InOut[pl.Tensor[[17, 2, POOL, 128, 256], pl.BF16]],
    conv_snapshots: pl.InOut[pl.Tensor[[4, STATE_SLOTS, 48, 4, 5120], pl.BF16]],
    recurrent_snapshots: pl.InOut[pl.Tensor[[1, STATE_SLOTS, 48, 3504, 128], pl.FP32]],
    tails: pl.InOut[pl.Tensor[[32, 5120], pl.BF16]],
    accepted_counts: pl.InOut[pl.Tensor[[B], pl.INT32]],
    hidden_out: pl.Out[pl.Tensor[[R, 5120], pl.BF16]],
    logits_out: pl.Out[pl.Tensor[[L, 124160], pl.BF16]],
    decision_out: pl.Out[pl.Tensor[[L, 16], pl.FP32]],
    global_tokens: pl.Out[pl.Tensor[[DECISION_ROWS], pl.INT32]],
    accepted_tokens: pl.Out[pl.Tensor[[B, 4], pl.INT32]],
    proposal_tokens_out: pl.Out[pl.Tensor[[B, 3], pl.INT32]],
    proposal_scores_out: pl.Out[pl.Tensor[[B, 3], pl.FP32]],
    snapshot_mode: pl.Scalar[pl.INT32],
    rank: pl.Scalar[pl.INT32],
    max_count: pl.Scalar[pl.INT32],
    verify_mode: pl.Scalar[pl.INT32],
    qkv_mode: pl.Scalar[pl.INT32],
):
    model_fwd_body(
        input_ids, embedding, final_gamma, lm_head, input_gamma, post_gamma, mlp_gate_up, mlp_down, delta_qkv,
        delta_z, delta_out, delta_a, delta_b, delta_conv, delta_a_log, delta_dt_bias, delta_norm, full_qkv,
        full_q_gamma, full_k_gamma, full_out, mtp_fc, mtp_embedding_gamma, mtp_hidden_gamma, mtp_final_gamma,
        mtp_input_gamma, mtp_post_gamma, mtp_q_gamma, mtp_k_gamma, mtp_q, mtp_k, mtp_v, mtp_out, mtp_mlp_gate,
        mtp_mlp_up, mtp_mlp_down, counts, row_offsets, row_sequences, positions, slot_ids, cos, sin,
        block_tables, conv_states, recurrent_states, key_pool, value_pool, conv_snapshots, recurrent_snapshots,
        hidden_out, logits_out, snapshot_mode, comm_data, comm_signals, rank, max_count, decision_valid,
        decision_out, verify_mode, qkv_mode, verify_data, projection_window, verify_signal, short_signals,
        global_tokens, accepted_counts, accepted_tokens,
    )
    if verify_mode == 1:
        draft_after_verify_body(
            input_ids, hidden_out, proposal_tokens_out, proposal_scores_out, embedding, lm_head, mtp_fc,
            mtp_embedding_gamma, mtp_hidden_gamma, mtp_final_gamma, mtp_input_gamma, mtp_post_gamma, mtp_q_gamma,
            mtp_k_gamma, mtp_q, mtp_k, mtp_v, mtp_out, mtp_mlp_gate, mtp_mlp_up, mtp_mlp_down, row_offsets,
            row_sequences, positions, slot_ids, accepted_counts, accepted_tokens, block_tables, key_pool,
            value_pool, tails, cos_step1, sin_step1, cos_step2, sin_step2, cos_step3, sin_step3, comm_data,
            comm_signals, rank,
        )


@pl.jit.host
def model_host(
    input_ids: pl.Tensor[[2, R], pl.INT32],
    embedding: pl.Tensor[[2, 248320, 5120], pl.BF16],
    final_gamma: pl.Tensor[[2, 1, 5120], pl.FP32],
    lm_head: pl.Tensor[[2, 124160, 5120], pl.BF16],
    input_gamma: pl.Tensor[[2, 64, 5120], pl.FP32],
    post_gamma: pl.Tensor[[2, 64, 5120], pl.FP32],
    mlp_gate_up: pl.Tensor[[2, 64, 17408, 5120], pl.BF16, pl.NZ],
    mlp_down: pl.Tensor[[2, 327680, 8704], pl.BF16],
    delta_qkv: pl.Tensor[[2, 245760, 5120], pl.BF16],
    delta_z: pl.Tensor[[2, 147456, 5120], pl.BF16],
    delta_out: pl.Tensor[[2, 245760, 3072], pl.BF16],
    delta_a: pl.Tensor[[2, 6144, 5120], pl.BF16],
    delta_b: pl.Tensor[[2, 6144, 5120], pl.BF16],
    delta_conv: pl.Tensor[[2, 192, 5120], pl.BF16],
    delta_a_log: pl.Tensor[[2, 48, 32], pl.BF16],
    delta_dt_bias: pl.Tensor[[2, 48, 32], pl.BF16],
    delta_norm: pl.Tensor[[2, 48, 128], pl.BF16],
    full_qkv: pl.Tensor[[2, 114688, 5120], pl.BF16],
    full_q_gamma: pl.Tensor[[2, 16, 256], pl.FP32],
    full_k_gamma: pl.Tensor[[2, 16, 256], pl.FP32],
    full_out: pl.Tensor[[2, 81920, 3072], pl.BF16],
    mtp_fc: pl.Tensor[[2, 5120, 5120], pl.BF16],
    mtp_embedding_gamma: pl.Tensor[[2, 1, 5120], pl.FP32],
    mtp_hidden_gamma: pl.Tensor[[2, 1, 5120], pl.FP32],
    mtp_final_gamma: pl.Tensor[[2, 1, 5120], pl.FP32],
    mtp_input_gamma: pl.Tensor[[2, 1, 5120], pl.FP32],
    mtp_post_gamma: pl.Tensor[[2, 1, 5120], pl.FP32],
    mtp_q_gamma: pl.Tensor[[2, 1, 256], pl.FP32],
    mtp_k_gamma: pl.Tensor[[2, 1, 256], pl.FP32],
    mtp_q: pl.Tensor[[2, 6144, 5120], pl.BF16],
    mtp_k: pl.Tensor[[2, 512, 5120], pl.BF16],
    mtp_v: pl.Tensor[[2, 512, 5120], pl.BF16],
    mtp_out: pl.Tensor[[2, 5120, 3072], pl.BF16],
    mtp_mlp_gate: pl.Tensor[[2, 8704, 5120], pl.BF16],
    mtp_mlp_up: pl.Tensor[[2, 8704, 5120], pl.BF16],
    mtp_mlp_down: pl.Tensor[[2, 5120, 8704], pl.BF16],
    counts: pl.Tensor[[2, B], pl.INT32],
    row_offsets: pl.Tensor[[2, B], pl.INT32],
    row_sequences: pl.Tensor[[2, R], pl.INT32],
    positions: pl.Tensor[[2, B], pl.INT32],
    slot_ids: pl.Tensor[[2, B], pl.INT32],
    cos: pl.Tensor[[2, R, 64], pl.BF16],
    sin: pl.Tensor[[2, R, 64], pl.BF16],
    cos_step1: pl.Tensor[[2, R, 64], pl.BF16],
    sin_step1: pl.Tensor[[2, R, 64], pl.BF16],
    cos_step2: pl.Tensor[[2, R, 64], pl.BF16],
    sin_step2: pl.Tensor[[2, R, 64], pl.BF16],
    cos_step3: pl.Tensor[[2, R, 64], pl.BF16],
    sin_step3: pl.Tensor[[2, R, 64], pl.BF16],
    block_tables: pl.Tensor[[2, 32, TABLE], pl.INT32],
    decision_valid: pl.Tensor[[2, L], pl.INT32],
    conv_states: pl.InOut[pl.Tensor[[2, STATE_SLOTS, 48, 4, 5120], pl.BF16]],
    recurrent_states: pl.InOut[pl.Tensor[[2, STATE_SLOTS, 48, 24, 128, 128], pl.FP32]],
    key_pool: pl.InOut[pl.Tensor[[2, 17, 2, POOL, 128, 256], pl.BF16]],
    value_pool: pl.InOut[pl.Tensor[[2, 17, 2, POOL, 128, 256], pl.BF16]],
    conv_snapshots: pl.InOut[pl.Tensor[[2, 4, STATE_SLOTS, 48, 4, 5120], pl.BF16]],
    recurrent_snapshots: pl.InOut[pl.Tensor[[2, 1, STATE_SLOTS, 48, 3504, 128], pl.FP32]],
    tails: pl.InOut[pl.Tensor[[2, 32, 5120], pl.BF16]],
    accepted_counts: pl.InOut[pl.Tensor[[2, B], pl.INT32]],
    hidden_out: pl.Out[pl.Tensor[[2, R, 5120], pl.BF16]],
    logits_out: pl.Out[pl.Tensor[[2, L, 124160], pl.BF16]],
    decision_out: pl.Out[pl.Tensor[[2, L, 16], pl.FP32]],
    accepted_tokens: pl.Out[pl.Tensor[[2, B, 4], pl.INT32]],
    proposal_tokens_out: pl.Out[pl.Tensor[[2, B, 3], pl.INT32]],
    proposal_scores_out: pl.Out[pl.Tensor[[2, B, 3], pl.FP32]],
    snapshot_mode: pl.Scalar[pl.INT32],
    max_count: pl.Scalar[pl.INT32],
    fused_mode: pl.Scalar[pl.INT32],
    qkv_mode: pl.Scalar[pl.INT32],
):
    # Target and verification execute sequentially, while the inlined MTP3
    # drafter reuses the target data window after its final epoch. Keep a
    # separate verification signal/data pair because verification uses a
    # different epoch protocol than the model's 128-step reductions.
    data_buffer = pld.alloc_window_buffer([16384, 5120], dtype=pl.FP32)
    signal_buffer = pld.alloc_window_buffer([2, 1], dtype=pl.INT32)
    verify_data_buffer = pld.alloc_window_buffer([DECISION_ROWS, 8], dtype=pl.FP32)
    projection_window_buffer = pld.alloc_window_buffer([PROJECTION_WINDOW_ROWS, 5120], dtype=pl.BF16)
    verify_signal_buffer = pld.alloc_window_buffer([2, 1], dtype=pl.INT32)
    short_signal_buffer = pld.alloc_window_buffer([2, 512], dtype=pl.INT32)
    global_tokens = pl.create_tensor([2, DECISION_ROWS], dtype=pl.INT32)
    for rank in pl.range(2):
        data = pld.window(data_buffer, [16384, 5120], dtype=pl.FP32)
        signal = pld.window(signal_buffer, [2, 1], dtype=pl.INT32)
        verify_data = pld.window(verify_data_buffer, [DECISION_ROWS, 8], dtype=pl.FP32)
        projection_window = pld.window(projection_window_buffer, [PROJECTION_WINDOW_ROWS, 5120], dtype=pl.BF16)
        verify_signal = pld.window(verify_signal_buffer, [2, 1], dtype=pl.INT32)
        short_signal = pld.window(short_signal_buffer, [2, 512], dtype=pl.INT32)
        decode_target_and_draft(
            input_ids[rank], embedding[rank], final_gamma[rank], lm_head[rank], input_gamma[rank],
            post_gamma[rank], mlp_gate_up[rank], mlp_down[rank], delta_qkv[rank], delta_z[rank],
            delta_out[rank], delta_a[rank], delta_b[rank], delta_conv[rank], delta_a_log[rank],
            delta_dt_bias[rank], delta_norm[rank], full_qkv[rank], full_q_gamma[rank], full_k_gamma[rank],
            full_out[rank], mtp_fc[rank], mtp_embedding_gamma[rank], mtp_hidden_gamma[rank],
            mtp_final_gamma[rank], mtp_input_gamma[rank], mtp_post_gamma[rank], mtp_q_gamma[rank],
            mtp_k_gamma[rank], mtp_q[rank], mtp_k[rank], mtp_v[rank], mtp_out[rank], mtp_mlp_gate[rank],
            mtp_mlp_up[rank], mtp_mlp_down[rank], counts[rank], row_offsets[rank], row_sequences[rank],
            positions[rank], slot_ids[rank], cos[rank], sin[rank], cos_step1[rank], sin_step1[rank],
            cos_step2[rank], sin_step2[rank], cos_step3[rank], sin_step3[rank], block_tables[rank],
            decision_valid[rank], data, signal, verify_data, projection_window, verify_signal,
            short_signal, conv_states[rank], recurrent_states[rank], key_pool[rank], value_pool[rank],
            conv_snapshots[rank], recurrent_snapshots[rank], tails[rank], accepted_counts[rank],
            hidden_out[rank], logits_out[rank], decision_out[rank], global_tokens[rank],
            accepted_tokens[rank], proposal_tokens_out[rank], proposal_scores_out[rank], snapshot_mode,
            rank, max_count, fused_mode, qkv_mode, device=rank,
        )

    if qkv_mode == 1:
        if fused_mode != 1:
            for rank in pl.range(2):
                data = pld.window(data_buffer, [16384, 5120], dtype=pl.FP32)
                signal = pld.window(signal_buffer, [2, 1], dtype=pl.INT32)
                seed_drafter_mixed_cache(
                    input_ids[rank], hidden_out[rank], embedding[rank],
                    mtp_embedding_gamma[rank], mtp_hidden_gamma[rank], mtp_input_gamma[rank],
                    mtp_fc[rank], mtp_k[rank], mtp_v[rank], mtp_k_gamma[rank],
                    counts[rank], row_offsets[rank], row_sequences[rank], positions[rank],
                    slot_ids[rank], accepted_counts[rank], cos[rank], sin[rank], block_tables[rank],
                    data, signal, tails[rank], key_pool[rank], value_pool[rank],
                    rank, fused_mode, device=rank,
                )


__all__ = [
    "model_fwd_body",
    "decode_target_and_draft",
    "model_host",
    "drafter_mtp3_host",
    "zero_state_host",
    "restore_host",
    "cache_copy_pages_host",
    "prefix_restore_host",
]
